"""
Foundation-model baseline: fine-tune a SatMAE-class ViT encoder.

Checkpoint (SatMAE, fMoW-RGB pre-training, ViT-Large):
    wget https://zenodo.org/record/7369797/files/fmow_pretrain.pth \
         -O data/fmow_pretrain.pth
Requires `timm` in the venv:  pip install timm

The encoder is RGB; we feed the RED/GREEN/BLUE Landsat bands through a 1x1
input adapter initialised to identity on RGB (other bands contribute via a
small random weight so the model may still use them: --in-bands all|rgb).
Heads mirror HeteroResNet (mu + logvar), so this baseline drops into the same
UQ tables ('learned' variant loss by default; --variant both gives the FM the
same n-anchoring as ours for a fair "is it the backbone or the loss?" test).

Usage:
    python -m src.fm_baseline --ckpt data/fmow_pretrain.pth \
        --variant learned --epochs 8
    python -m src.fm_baseline --model vit_base_patch16_224 --variant learned  # no ckpt: timm ImageNet
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import ClusterImageUQDataset, make_norm
from .evaluate import evaluate_predictions, regression_metrics
from .losses import VARIANTS, uq_loss
from .train_uq import _predict, attach_var_a, finalize_vars
from .uq_metrics import evaluate_uq_predictions, gaussian_nll
from .utils import get_logger, set_seed

log = get_logger()


class FMRegressor(nn.Module):
    """timm ViT trunk + band adapter + mu/logvar heads."""

    def __init__(self, model_name: str, ckpt: str | None, in_ch: int,
                 dropout: float = 0.2):
        super().__init__()
        import timm
        self.trunk = timm.create_model(model_name, pretrained=(ckpt is None),
                                       num_classes=0)
        if ckpt:
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            sd = sd.get("model", sd)
            sd = {k: v for k, v in sd.items()
                  if not k.startswith(("decoder", "mask_token"))}
            missing, unexpected = self.trunk.load_state_dict(sd, strict=False)
            log.info("loaded FM ckpt: %d missing, %d unexpected keys",
                     len(missing), len(unexpected))
        self.adapter = nn.Conv2d(in_ch, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            w = torch.randn(3, in_ch, 1, 1) * 0.01
            for out_c, src in zip(range(3), config.RGB_BANDS):
                if src < in_ch:
                    w[out_c, src, 0, 0] = 1.0
            self.adapter.weight.copy_(w)
        feat = self.trunk.num_features
        self.dropout = nn.Dropout(dropout)
        self.mu_head = nn.Linear(feat, 1)
        self.logvar_head = nn.Linear(feat, 1)

    def forward(self, x):
        f = self.dropout(self.trunk(self.adapter(x)))
        return self.mu_head(f).squeeze(-1), self.logvar_head(f).squeeze(-1)


def train(args) -> None:
    set_seed(args.seed)
    cfg = config.CNN
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.workers
    cfg.crop_size = 224
    bands = (config.RGB_BANDS if args.in_bands == "rgb"
             else list(range(config.N_BANDS)))
    cfg.bands = bands
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"fm_{args.model.split('_')[0]}_{args.variant}"
    log.info("run=%s device=%s bands=%s", name, device, bands)

    index = pd.read_parquet(config.INDEX_PARQUET)
    index = attach_var_a(index, args.target, args.s2_route)
    norm = make_norm(index, args.target)
    bm, bs, ym, ys = norm

    def loader(split, shuffle, max_n=None):
        idx = index
        if max_n is not None and split == "train":
            g = idx[idx["split"] == split]
            keep = g.sample(min(max_n, len(g)),
                            random_state=config.SEED)["DHSID_EA"]
            idx = idx[(idx["split"] != split) | idx["DHSID_EA"].isin(keep)]
        ds = ClusterImageUQDataset(idx, split, args.target, bands, 224,
                                   train_aug=shuffle, band_mean=bm,
                                   band_std=bs, y_mean=ym, y_std=ys)
        if len(ds) == 0:
            return None, ds
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                          num_workers=cfg.num_workers, pin_memory=True,
                          drop_last=shuffle), ds

    tr_dl, tr_ds = loader("train", True, args.max_train)
    va_dl, va_ds = loader("val", False)
    te_dl, te_ds = loader("test", False)
    log.info("train=%d val=%d test=%d", len(tr_ds), len(va_ds), len(te_ds))

    model = FMRegressor(args.model, args.ckpt, in_ch=len(bands)).to(device)
    if args.grad_checkpointing and hasattr(model.trunk, "set_grad_checkpointing"):
        model.trunk.set_grad_checkpointing()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_sel, best_state, patience = -1e18, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y, va_z, _ in tqdm(tr_dl, desc=f"[{name}] ep {ep}/{args.epochs}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            va_z = va_z.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                enabled=scaler.is_enabled()):
                mu, lv = model(x)
                loss = uq_loss(args.variant, mu, y, va_z, lv)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(x)
        sched.step()

        vp = _predict(model, va_dl, va_ds, device, ym, ys)
        vr2 = regression_metrics(vp["y_true"], vp["y_pred"])["r2_pearson"]
        if args.variant == "homo":
            sel = vr2
        else:
            vt = (vp["var_a"] if args.variant == "anchored"
                  else vp["var_e"] if args.variant == "learned"
                  else vp["var_a"] + vp["var_e"])
            sel = -gaussian_nll(vp["y_true"], vp["y_pred"], vt)
        log.info("epoch %d loss=%.4f val_r2=%.4f sel=%.4f (%.0fs)",
                 ep, running / len(tr_ds), vr2, sel, time.time() - t0)
        if sel > best_sel:
            best_sel, patience = sel, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 3:
                log.info("early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "model": args.model,
                "variant": args.variant, "bands": bands,
                "norm": {"band_mean": bm, "band_std": bs,
                         "y_mean": ym, "y_std": ys}},
               config.MODELS_DIR / f"{name}_{args.target}.pt")

    parts = [p for dl, ds in [(tr_dl, tr_ds), (va_dl, va_ds), (te_dl, te_ds)]
             if dl is not None
             for p in [_predict(model, dl, ds, device, ym, ys)]]
    preds = pd.concat(parts, ignore_index=True)
    homo_var = None
    if args.variant == "homo":
        v = preds[preds["split"] == "val"]
        homo_var = float(np.mean((v["y_true"] - v["y_pred"]) ** 2))
    preds = finalize_vars(preds, args.variant, homo_var)
    evaluate_predictions(preds[["DHSID_EA", "cname", "split",
                                "y_true", "y_pred"]].copy(), name, args.target)
    evaluate_uq_predictions(preds, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="SatMAE-class FM baseline")
    ap.add_argument("--model", default="vit_large_patch16_224")
    ap.add_argument("--ckpt", default=None, help="SatMAE fmow_pretrain.pth")
    ap.add_argument("--variant", default="learned", choices=list(VARIANTS))
    ap.add_argument("--in-bands", default="all", choices=["all", "rgb"])
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--s2-route", default="prior",
                    choices=["prior", "fixed1", "dhs"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
