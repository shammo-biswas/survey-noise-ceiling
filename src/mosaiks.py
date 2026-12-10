"""
MOSAIKS baseline (Rolf et al. 2021) -- random convolutional features + ridge.

Stage 1: sample P random KxK patches (all 8 bands) from train images and
         ZCA-whiten them -> fixed random filter bank.
Stage 2: featurise every cluster image on the GPU:
         z = conv(x, filters); feats = [mean ReLU(z - b), mean ReLU(-(z - b))]
         -> 2P dims, cached to outputs/mosaiks_features.parquet.
Stage 3: ridge regression, alpha selected on the val split, evaluated with the
         shared SustainBench protocol.

Usage:
    python -m src.mosaiks                       # end-to-end (features cached)
    python -m src.mosaiks --patches 4096        # richer features
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import config
from .evaluate import evaluate_predictions
from .utils import get_logger, load_json, load_npz, set_seed

log = get_logger()

MOSAIKS_FEATURES = config.OUTPUT_DIR / "mosaiks_features.parquet"


def sample_patches(index: pd.DataFrame, n_patches: int, k: int,
                   per_image: int = 8) -> np.ndarray:
    """Random KxK patches from random train images (bands-first)."""
    tr = index[index["split"] == "train"]
    n_img = int(np.ceil(n_patches / per_image))
    rows = tr.sample(min(n_img, len(tr)), random_state=config.SEED)
    patches = []
    for p in tqdm(rows["npz_path"], desc="sampling patches"):
        try:
            x = load_npz(p)
        except Exception:
            continue
        _, h, w = x.shape
        for _ in range(per_image):
            i = np.random.randint(0, h - k + 1)
            j = np.random.randint(0, w - k + 1)
            patches.append(x[:, i:i + k, j:j + k])
            if len(patches) >= n_patches:
                break
        if len(patches) >= n_patches:
            break
    P = np.stack(patches).astype(np.float64)                # (P, C, k, k)
    log.info("sampled %d patches of shape %s", len(P), P.shape[1:])
    return P


def zca_whiten(P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    flat = P.reshape(len(P), -1)
    flat -= flat.mean(0, keepdims=True)
    cov = np.cov(flat, rowvar=False)
    U, S, _ = np.linalg.svd(cov)
    W = U @ np.diag(1.0 / np.sqrt(S + eps)) @ U.T
    white = flat @ W
    white /= np.linalg.norm(white, axis=1, keepdims=True) + 1e-8
    return white.reshape(P.shape).astype(np.float32)


@torch.no_grad()
def featurize(index: pd.DataFrame, filters: np.ndarray, batch: int,
              bias: float = 1.0) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Wt = torch.from_numpy(filters).to(device)               # (P, C, k, k)
    stats = load_json(config.NORM_STATS_JSON)
    bm = torch.tensor(stats["mean"], device=device).view(1, -1, 1, 1)
    bs = torch.tensor(stats["std"], device=device).view(1, -1, 1, 1)

    ids, feats = [], []
    paths = list(zip(index["DHSID_EA"], index["npz_path"]))
    for i0 in tqdm(range(0, len(paths), batch), desc="mosaiks features"):
        chunk = paths[i0:i0 + batch]
        imgs, ok_ids = [], []
        for dhsid, p in chunk:
            try:
                imgs.append(load_npz(p))
                ok_ids.append(dhsid)
            except Exception:
                continue
        if not imgs:
            continue
        x = torch.from_numpy(np.stack(imgs)).to(device)
        x = (x - bm) / bs
        z = F.conv2d(x, Wt, stride=4)
        pos = F.relu(z - bias).mean(dim=(2, 3))
        neg = F.relu(-(z - bias)).mean(dim=(2, 3))
        f = torch.cat([pos, neg], dim=1).float().cpu().numpy()
        feats.append(f)
        ids.extend(ok_ids)
    F_all = np.vstack(feats)
    cols = [f"m{i}" for i in range(F_all.shape[1])]
    out = pd.DataFrame(F_all, columns=cols)
    out.insert(0, "DHSID_EA", ids)
    return out


def ridge_fit(index: pd.DataFrame, feats: pd.DataFrame, target: str) -> None:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = index.merge(feats, on="DHSID_EA", how="inner")
    cols = [c for c in feats.columns if c != "DHSID_EA"]
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]

    best_alpha, best_r2 = None, -1e9
    from .evaluate import regression_metrics
    for alpha in [1, 10, 100, 1000, 10000]:
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        m.fit(tr[cols].values, tr[target].values)
        r2 = regression_metrics(va[target].values,
                                m.predict(va[cols].values))["r2_pearson"]
        log.info("alpha=%-6g val r2=%.4f", alpha, r2)
        if r2 > best_r2:
            best_alpha, best_r2 = alpha, r2
    log.info("selected alpha=%g (val r2=%.4f)", best_alpha, best_r2)

    m = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    m.fit(tr[cols].values, tr[target].values)
    parts = []
    for s in ["train", "val", "test"]:
        g = df[df["split"] == s]
        if len(g) == 0:
            continue
        parts.append(pd.DataFrame({
            "DHSID_EA": g["DHSID_EA"].values, "cname": g["cname"].values,
            "split": s, "y_true": g[target].values,
            "y_pred": m.predict(g[cols].values)}))
    evaluate_predictions(pd.concat(parts, ignore_index=True),
                         "mosaiks", target)


def main() -> None:
    ap = argparse.ArgumentParser(description="MOSAIKS random-feature baseline")
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--patches", type=int, default=2048)
    ap.add_argument("--patch-size", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    set_seed()

    index = pd.read_parquet(config.INDEX_PARQUET)
    if MOSAIKS_FEATURES.exists() and not args.force:
        feats = pd.read_parquet(MOSAIKS_FEATURES)
        log.info("using cached features (%d rows)", len(feats))
    else:
        P = sample_patches(index, args.patches, args.patch_size)
        filters = zca_whiten(P)
        feats = featurize(index, filters, args.batch)
        feats.to_parquet(MOSAIKS_FEATURES, index=False)
        log.info("cached %d feature rows -> %s", len(feats), MOSAIKS_FEATURES)
    ridge_fit(index, feats, args.target)


if __name__ == "__main__":
    main()
