"""
Step 3 -- handcrafted features + band normalisation stats.

For the classical (non-deep) baselines we summarise each (8, 255, 255) image
into a compact fixed-length feature vector: per-band descriptive statistics plus
a few nightlights-specific features (nightlights is the single most predictive
band for asset wealth in the literature).

Per band (8):  mean, std, min, max, p10, p25, p50, p75, p90   -> 9 features
Nightlights extras:  fraction of lit pixels (>0), sum, max     -> 3 features
Total: 8*9 + 3 = 75 features.

We also compute per-band mean/std over the TRAIN split only and cache them to
band_norm_stats.json -- those are reused to normalise inputs for the CNN.

Features are cached to features.parquet keyed by DHSID_EA so re-runs are cheap.

Usage:
    python -m src.features                  # compute features + norm stats
    python -m src.features --workers 8
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config
from .utils import get_logger, load_npz, save_json

log = get_logger()

_PCTLS = [10, 25, 50, 75, 90]
_STAT_NAMES = ["mean", "std", "min", "max", "p10", "p25", "p50", "p75", "p90"]


def feature_names() -> list[str]:
    names = []
    for b in config.BAND_NAMES:
        names += [f"{b}_{s}" for s in _STAT_NAMES]
    names += ["NL_frac_lit", "NL_sum", "NL_max"]
    return names


def image_to_features(x: np.ndarray) -> np.ndarray:
    """(8, 255, 255) -> (75,) float32 feature vector."""
    flat = x.reshape(x.shape[0], -1)                       # (8, H*W)
    mean = flat.mean(1)
    std = flat.std(1)
    mn = flat.min(1)
    mx = flat.max(1)
    pct = np.percentile(flat, _PCTLS, axis=1)              # (5, 8)
    per_band = np.concatenate(
        [mean[:, None], std[:, None], mn[:, None], mx[:, None], pct.T], axis=1
    ).reshape(-1)                                          # (8*9,)

    nl = x[config.NIGHTLIGHTS_BAND]
    extras = np.array([(nl > 0).mean(), nl.sum(), nl.max()], dtype=np.float32)
    return np.concatenate([per_band, extras]).astype(np.float32)


def _worker(args):
    dhsid, path = args
    try:
        return dhsid, image_to_features(load_npz(path))
    except Exception as e:  # noqa: BLE001
        return dhsid, None


def compute_features(index: pd.DataFrame, workers: int) -> pd.DataFrame:
    jobs = list(zip(index["DHSID_EA"], index["npz_path"]))
    cols = feature_names()
    rows, ids, failed = [], [], 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="features"):
            dhsid, vec = f.result()
            if vec is None:
                failed += 1
                continue
            ids.append(dhsid)
            rows.append(vec)

    if failed:
        log.warning("%d images failed to load", failed)
    feats = pd.DataFrame(np.vstack(rows), columns=cols)
    feats.insert(0, "DHSID_EA", ids)
    return feats


def compute_norm_stats(index: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Per-band mean/std from the *train* split (used by the CNN loader).

    We reuse the per-pixel band means already in `feats` (BAND_mean) and combine
    them across clusters -- a close, cheap approximation of the global per-band
    mean/std that is plenty for input standardisation.
    """
    train_ids = set(index.loc[index["split"] == "train", "DHSID_EA"])
    tf = feats[feats["DHSID_EA"].isin(train_ids)]
    if len(tf) == 0:
        log.warning("no train clusters present; norm stats from ALL splits")
        tf = feats
    means, stds = [], []
    for b in config.BAND_NAMES:
        means.append(float(tf[f"{b}_mean"].mean()))
        # std of cluster-means as a robust per-band spread proxy
        stds.append(float(tf[f"{b}_mean"].std() + 1e-6))
    stats = {"bands": config.BAND_NAMES, "mean": means, "std": stds,
             "n_train_clusters": int(len(tf))}
    save_json(stats, config.NORM_STATS_JSON)
    log.info("wrote band norm stats -> %s", config.NORM_STATS_JSON)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute handcrafted features")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    args = ap.parse_args()

    index = pd.read_parquet(config.INDEX_PARQUET)
    log.info("index: %d clusters", len(index))

    if config.FEATURES_PARQUET.exists() and not args.force:
        cached = pd.read_parquet(config.FEATURES_PARQUET)
        missing = set(index["DHSID_EA"]) - set(cached["DHSID_EA"])
        if not missing:
            log.info("features already cached for all clusters -> %s",
                     config.FEATURES_PARQUET)
            compute_norm_stats(index, cached)
            return
        log.info("%d clusters missing from cache; computing those", len(missing))
        todo = index[index["DHSID_EA"].isin(missing)]
        new = compute_features(todo, args.workers)
        feats = pd.concat([cached, new], ignore_index=True)
    else:
        feats = compute_features(index, args.workers)

    feats.to_parquet(config.FEATURES_PARQUET, index=False)
    log.info("wrote %d feature rows -> %s", len(feats), config.FEATURES_PARQUET)
    compute_norm_stats(index, feats)


if __name__ == "__main__":
    main()
