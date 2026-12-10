"""
Extract frozen DINOv3-SAT embeddings over each cluster tile's RGB bands, cached
to outputs/dinov3_features.parquet (keyed by DHSID_EA). This is the FROZEN-PROBE
protocol -- DINOv3's own canonical evaluation: the backbone is never fine-tuned;
only the SANE heads (train_uq_features.py) train on top of these embeddings
(optionally fused with the multispectral summary features).

Model: facebook/dinov3-vitl16-pretrain-sat493m (Meta's satellite-pretrained
DINOv3, distilled ViT-L/16; ~300M params -- fits a 16 GB GPU). The 7B variant
does NOT fit; do not use it here.

DOMAIN-MISMATCH NOTE (state this in the paper): DINOv3-SAT is pretrained on
~0.6 m RGB Maxar imagery; SustainBench is ~30 m 8-band Landsat, and the single
most predictive band (nightlights) is outside its pretraining. This baseline
therefore tests whether a state-of-the-art satellite foundation model closes a
measurement-limited gap -- the paper predicts it will not, and the fusion with
the spectral branch is the strongest fair version of the comparison.

Requires:  pip install transformers ; accept the model license on HuggingFace
(the weights are gated) and export HF_TOKEN=<your token>.

Usage:
    export HF_TOKEN=hf_xxx
    python -m src.dinov3_features --limit 32          # smoke test (32 tiles)
    python -m src.dinov3_features --batch 32          # full extraction (cached)
    python -m src.dinov3_features --pool mean          # patch-mean instead of CLS
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import config
from .utils import get_logger, load_npz

log = get_logger()

DINOV3_FEATURES = config.OUTPUT_DIR / "dinov3_features.parquet"
DEFAULT_MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def rgb_stretch(x: np.ndarray) -> np.ndarray:
    """(8,H,W) reflectance tile -> (3,H,W) float in [0,1] via per-band 2-98
    percentile stretch on the RED/GREEN/BLUE Landsat bands (standard satellite
    RGB visualisation, which is what DINOv3-SAT's pretraining distribution
    resembles)."""
    rgb = x[[2, 1, 0]].astype(np.float32)          # RED, GREEN, BLUE
    out = np.empty_like(rgb)
    for i in range(3):
        lo, hi = np.percentile(rgb[i], [2, 98])
        out[i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return out


def load_model(model_id: str, device, token: str | None):
    from transformers import AutoModel
    log.info("loading %s ...", model_id)
    model = AutoModel.from_pretrained(model_id, token=token)
    return model.eval().to(device)


@torch.no_grad()
def _embed(model, pixel_values, pool: str) -> np.ndarray:
    out = model(pixel_values=pixel_values)
    if pool == "cls":
        if getattr(out, "pooler_output", None) is not None:
            f = out.pooler_output
        else:
            f = out.last_hidden_state[:, 0]        # CLS token
    else:  # mean over patch tokens (drop CLS + any register tokens = first k)
        h = out.last_hidden_state
        f = h[:, 1:].mean(dim=1)
    return f.float().cpu().numpy()


@torch.no_grad()
def extract(index: pd.DataFrame, model, device, batch: int, size: int,
            pool: str) -> pd.DataFrame:
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    paths = list(zip(index["DHSID_EA"], index["npz_path"]))
    ids, feats = [], []
    for i0 in tqdm(range(0, len(paths), batch), desc="dinov3"):
        imgs, ok = [], []
        for dhsid, p in paths[i0:i0 + batch]:
            try:
                imgs.append(rgb_stretch(load_npz(p)))
                ok.append(dhsid)
            except Exception:  # noqa: BLE001
                continue
        if not imgs:
            continue
        t = torch.from_numpy(np.stack(imgs)).float().to(device)
        t = F.interpolate(t, size=(size, size), mode="bilinear",
                          align_corners=False)
        t = (t - mean) / std
        with torch.autocast(device_type=device.type,
                            enabled=(device.type == "cuda")):
            f = _embed(model, t, pool)
        feats.append(f)
        ids.extend(ok)
    F_all = np.vstack(feats)
    df = pd.DataFrame(F_all, columns=[f"d{i}" for i in range(F_all.shape[1])])
    df.insert(0, "DHSID_EA", ids)
    log.info("extracted %d embeddings of dim %d", len(df), F_all.shape[1])
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen DINOv3-SAT feature cache")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224, help="resize (mult of 16)")
    ap.add_argument("--pool", default="cls", choices=["cls", "mean"])
    ap.add_argument("--out", default=str(DINOV3_FEATURES),
                    help="output cache path (use a distinct file for ablations, "
                         "e.g. a mean-pooled or 7B cache)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only N tiles (smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_path = __import__("pathlib").Path(args.out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    token = os.environ.get("HF_TOKEN")
    if token is None:
        log.warning("HF_TOKEN not set; gated model download will fail if the "
                    "weights are not already cached")

    index = pd.read_parquet(config.INDEX_PARQUET)
    if args.limit:
        index = index.head(args.limit)

    if out_path.exists() and not args.force and not args.limit:
        cached = pd.read_parquet(out_path)
        missing = set(index["DHSID_EA"]) - set(cached["DHSID_EA"])
        if not missing:
            log.info("all %d embeddings already cached -> %s", len(index),
                     out_path)
            return
        log.info("%d missing embeddings; computing those", len(missing))
        index = index[index["DHSID_EA"].isin(missing)]
    else:
        cached = None

    model = load_model(args.model, device, token)
    new = extract(index, model, device, args.batch, args.size, args.pool)
    if args.limit:
        log.info("smoke test OK (%d tiles, dim %d) -- not written; rerun "
                 "without --limit for the full cache", len(new),
                 new.shape[1] - 1)
        return
    out = pd.concat([cached, new], ignore_index=True) if cached is not None else new
    out.to_parquet(out_path, index=False)
    log.info("wrote %d rows -> %s", len(out), out_path)


if __name__ == "__main__":
    main()
