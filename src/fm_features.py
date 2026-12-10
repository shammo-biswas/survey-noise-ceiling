"""
Generalized frozen-probe feature extractor for additional satellite foundation
models (beyond DINOv3-SAT, which has its own extractor). Same protocol: frozen
encoder -> cached embeddings -> SANE heads via train_uq_features --dino-cache.

Backends:
  prithvi : Prithvi-EO-2.0 (IBM/NASA; 30 m HLS multispectral -- the closest
            domain match to our Landsat tiles). Inputs 6 HLS bands
            [Blue, Green, Red, NIR, SWIR1, SWIR2] = our bands [0,1,2,6,3,4].
            Ungated on HuggingFace; loaded with trust_remote_code.
  hf      : any transformers AutoModel RGB ViT (fallback / other FMs);
            RGB-stretch preprocessing like the DINOv3 extractor.

Usage:
    python -m src.fm_features --backend prithvi --limit 8     # integration smoke
    python -m src.fm_features --backend prithvi --batch 16    # full cache
    # then:
    python -m src.train_uq_features --variant both --features dino+spec \
        --dino-cache outputs/prithvi_features.parquet --tag prithvi
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from . import config
from .dinov3_features import rgb_stretch
from .utils import get_logger, load_npz

log = get_logger()

PRITHVI_ID = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
# our Landsat band indices for Prithvi's expected [B, G, R, NIR, SWIR1, SWIR2]
PRITHVI_BANDS = [0, 1, 2, 6, 3, 4]


def _load_prithvi(device):
    """Direct instantiation from the repo's own prithvi_mae.py + config +
    weights (the repo is not AutoModel-compatible). Returns (model, mean, std,
    num_frames); mean/std are in the repo's HLS reflectance x10000 scale."""
    import importlib.util
    import json
    from huggingface_hub import hf_hub_download
    code = hf_hub_download(PRITHVI_ID, "prithvi_mae.py")
    cfgp = hf_hub_download(PRITHVI_ID, "config.json")
    wts = hf_hub_download(PRITHVI_ID, "Prithvi_EO_V2_300M.pt")
    spec = importlib.util.spec_from_file_location("prithvi_mae", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pc = json.load(open(cfgp))["pretrained_cfg"]
    model = mod.PrithviMAE(
        img_size=pc["img_size"], patch_size=pc["patch_size"],
        num_frames=pc["num_frames"], in_chans=pc["in_chans"],
        embed_dim=pc["embed_dim"], depth=pc["depth"],
        num_heads=pc["num_heads"],
        decoder_embed_dim=pc["decoder_embed_dim"],
        decoder_depth=pc["decoder_depth"],
        decoder_num_heads=pc["decoder_num_heads"],
        mlp_ratio=pc["mlp_ratio"],
        coords_encoding=pc.get("coords_encoding", []),
        coords_scale_learn=pc.get("coords_scale_learn", False))
    sd = torch.load(wts, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log.info("Prithvi loaded: %d missing / %d unexpected keys",
             len(missing), len(unexpected))
    mean = np.asarray(pc["mean"], np.float32)
    std = np.asarray(pc["std"], np.float32)
    return model.eval().to(device), mean, std, pc["num_frames"]


@torch.no_grad()
def _prithvi_embed(model, x, num_frames):
    """x: (B, 6, H, W) normalised -> (B, D). Prithvi is a temporal MAE ViT
    with a (1,16,16) patch grid over num_frames frames; we replicate the
    single tile across the pretrained frames and mean-pool patch tokens."""
    t = x.unsqueeze(2).repeat(1, 1, num_frames, 1, 1)   # (B, C, T, H, W)
    enc = model.forward_encoder if hasattr(model, "forward_encoder") else None
    if enc is not None:
        out = enc(t, mask_ratio=0.0)
    else:
        out = model.encoder(t, mask_ratio=0.0)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out[:, 1:].mean(1).float().cpu().numpy()     # drop CLS, mean pool


def extract_prithvi(index, device, batch, size, limit=None):
    model, mean_np, std_np, num_frames = _load_prithvi(device)
    mean = torch.tensor(mean_np, device=device).view(1, 6, 1, 1)
    std = torch.tensor(std_np, device=device).view(1, 6, 1, 1)
    paths = list(zip(index["DHSID_EA"], index["npz_path"]))
    if limit:
        paths = paths[:limit]
    ids, feats = [], []
    for i0 in tqdm(range(0, len(paths), batch), desc="prithvi"):
        imgs, ok = [], []
        for dhsid, p in paths[i0:i0 + batch]:
            try:
                x = load_npz(p)[PRITHVI_BANDS]
                imgs.append(np.clip(x, 0, 1) * 10000.0)   # repo's HLS scale
                ok.append(dhsid)
            except Exception:  # noqa: BLE001
                continue
        if not imgs:
            continue
        t = torch.from_numpy(np.stack(imgs)).float().to(device)
        t = torch.nn.functional.interpolate(t, (size, size), mode="bilinear",
                                            align_corners=False)
        t = (t - mean) / std
        with torch.autocast(device_type=device.type,
                            enabled=device.type == "cuda"):
            f = _prithvi_embed(model, t, num_frames)
        feats.append(f)
        ids.extend(ok)
    F = np.vstack(feats)
    df = pd.DataFrame(F, columns=[f"d{i}" for i in range(F.shape[1])])
    df.insert(0, "DHSID_EA", ids)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="prithvi", choices=["prithvi", "hf"])
    ap.add_argument("--model", default=None, help="hf backend: model id")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index = pd.read_parquet(config.INDEX_PARQUET)
    out = Path(args.out or (config.OUTPUT_DIR / f"{args.backend}_features.parquet"))

    if args.backend == "prithvi":
        df = extract_prithvi(index, device, args.batch, args.size, args.limit)
    else:
        # generic RGB ViT via the DINOv3 machinery
        from .dinov3_features import extract, load_model
        model = load_model(args.model, device, os.environ.get("HF_TOKEN"))
        if args.limit:
            index = index.head(args.limit)
        df = extract(index, model, device, args.batch, args.size, "cls")

    if args.limit:
        log.info("smoke OK: %d tiles, dim %d -- rerun without --limit",
                 len(df), df.shape[1] - 1)
        return
    df.to_parquet(out, index=False)
    log.info("wrote %d rows -> %s", len(df), out)


if __name__ == "__main__":
    main()
