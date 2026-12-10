"""Zero-shot level predictions on the SustainBench LSMS images.

Applies our DHS-trained level models, unchanged, to every LSMS cluster-year
image (2,763 tiles, same 8-band 255x255 SustainBench format as the DHS tiles),
for the change-r^2 bonus of src.lsms_change. No LSMS label is used.

    python -m src.lsms_predict                    # ResNet SANE flagship
    python -m src.lsms_predict --sources resnet sanef   # + SANE-F (needs DINOv3-SAT
                                                         #   weights: HF_TOKEN)
Writes outputs/metrics/lsms_level_preds.parquet (lsms_id, source, y_pred, var_e).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .losses import model_var
from .utils import get_logger, load_json, load_npz

log = get_logger()
LSMS = config.RAW_DIR / "sustainbench_lsms"
OUT = config.METRICS_DIR / "lsms_level_preds.parquet"


def lsms_index() -> pd.DataFrame:
    d = pd.read_csv(LSMS / "drive" / "lsms_asset_indices.csv", dtype={"cluster_id": str})
    d["npz_path"] = [str(LSMS / "images" / f"{c}_{y}" / f"{i}.npz")
                     for c, y, i in zip(d.country, d.year, d.lsms_id)]
    assert all(Path(p).exists() for p in d.npz_path), "missing LSMS image"
    return d


def _crop(x: np.ndarray, c: int = 224) -> np.ndarray:
    t = (x.shape[1] - c) // 2
    return x[:, t:t + c, t:t + c]


@torch.no_grad()
def predict_resnet(idx: pd.DataFrame, dev, batch: int = 64) -> pd.DataFrame:
    from .models import HeteroResNet
    ck = torch.load(config.MODELS_DIR / "uq_both_2stage_asset_index.pt",
                    map_location="cpu", weights_only=False)
    cfg, nm = ck["cfg"], ck["norm"]
    bands = cfg["bands"]
    model = HeteroResNet(cfg["backbone"], in_ch=len(bands), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dev)
    bm = np.asarray(nm["band_mean"], np.float32)[bands][:, None, None]
    bs = np.asarray(nm["band_std"], np.float32)[bands][:, None, None]
    mu, ve = [], []
    for i0 in range(0, len(idx), batch):
        x = np.stack([(_crop(load_npz(p)[bands], cfg["crop_size"]) - bm) / bs
                      for p in idx.npz_path.values[i0:i0 + batch]]).astype(np.float32)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            m, lv = model(torch.from_numpy(x).to(dev))
        mu.append(m.float().cpu().numpy())
        ve.append(model_var(lv.float()).cpu().numpy())
    ys, ym = nm["y_std"], nm["y_mean"]
    return pd.DataFrame({"lsms_id": idx.lsms_id.values, "source": "uq_both_2stage",
                         "y_pred": np.concatenate(mu) * ys + ym,
                         "var_e": np.concatenate(ve) * ys ** 2})


@torch.no_grad()
def predict_sanef(idx: pd.DataFrame, dev, batch: int = 32) -> pd.DataFrame:
    import torch.nn.functional as F
    from .dinov3_features import DEFAULT_MODEL, IMAGENET_MEAN, IMAGENET_STD, load_model, rgb_stretch, _embed
    from .train_uq_hybrid import SPEC_BANDS, HybridSANE
    dino = load_model(DEFAULT_MODEL, dev, os.environ.get("HF_TOKEN"))
    mean, std = IMAGENET_MEAN.to(dev), IMAGENET_STD.to(dev)
    feats = []
    for i0 in range(0, len(idx), batch):
        t = torch.from_numpy(np.stack([rgb_stretch(load_npz(p))
                                       for p in idx.npz_path.values[i0:i0 + batch]])).float().to(dev)
        t = (F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            feats.append(_embed(dino, t, "cls"))
    feats = np.vstack(feats).astype(np.float32)
    del dino
    ck = torch.load(config.MODELS_DIR / "hybridsane_both_flag_2stage_asset_index.pt",
                    map_location="cpu", weights_only=False)
    model = HybridSANE(feats.shape[1])
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dev)
    st = load_json(config.NORM_STATS_JSON)
    bm = np.asarray(st["mean"], np.float32)[SPEC_BANDS][:, None, None]
    bs = np.asarray(st["std"], np.float32)[SPEC_BANDS][:, None, None]
    mu, ve = [], []
    for i0 in range(0, len(idx), 64):
        x = np.stack([(_crop(load_npz(p)[SPEC_BANDS]) - bm) / bs
                      for p in idx.npz_path.values[i0:i0 + 64]]).astype(np.float32)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            m, lv = model(torch.from_numpy(x).to(dev), torch.from_numpy(feats[i0:i0 + 64]).to(dev))
        mu.append(m.float().cpu().numpy())
        ve.append(model_var(lv.float()).cpu().numpy())
    ys, ym = ck["norm"]["y_std"], ck["norm"]["y_mean"]
    return pd.DataFrame({"lsms_id": idx.lsms_id.values, "source": "hybridsane_both_flag_2stage",
                         "y_pred": np.concatenate(mu) * ys + ym,
                         "var_e": np.concatenate(ve) * ys ** 2})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=["resnet"], choices=["resnet", "sanef"])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = lsms_index()
    log.info("LSMS tiles: %d", len(idx))
    old = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()
    parts = []
    for s in args.sources:
        p = predict_resnet(idx, dev) if s == "resnet" else predict_sanef(idx, dev)
        r2 = np.corrcoef(idx.asset_index, p.y_pred)[0, 1] ** 2
        log.info("[%s] zero-shot LEVEL r2 vs LSMS asset index = %.3f", s, r2)
        parts.append(p)
    new = pd.concat(parts)
    if len(old):
        old = old[~old.source.isin(new.source.unique())]
    pd.concat([old, new], ignore_index=True).to_parquet(OUT, index=False)
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
