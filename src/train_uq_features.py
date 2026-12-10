"""
Feature-space SANE: frozen DINOv3-SAT embeddings (+ optional 75-dim spectral
summary that carries nightlights/SWIR the RGB backbone never saw) -> a small MLP
with SANE mean and model-variance heads, trained with the SAME anchored
heteroscedastic loss and evaluated through the identical pipeline. Output preds
match train_uq's schema, so these runs appear in Table 1 and feed recalibrate.py.

This realises the hybrid design: RGB->DINOv3-SAT embedding FUSED with a spectral
branch, then SANE heads -- the strongest fair way to give a state-of-the-art
satellite foundation model every chance on this measurement-limited benchmark.

Variants (same as train_uq): homo / learned / anchored / both, with beta-NLL and
the two-stage (--freeze-mean --init-from) recipe. Training is fast (MLP on cached
features), CPU or GPU.

Usage (after src.dinov3_features):
    python -m src.train_uq_features --variant both --features dino+spec
    python -m src.train_uq_features --variant anchored --features dino
    # two-stage flagship:
    python -m src.train_uq_features --variant anchored --features dino+spec --tag flag
    python -m src.train_uq_features --variant both --features dino+spec --tag flag \
        --init-from outputs/models/featsane_anchored_dino+spec_flag_asset_index.pt --freeze-mean --epochs 40
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .dinov3_features import DINOV3_FEATURES
from .evaluate import evaluate_predictions, regression_metrics
from .features import feature_names
from .losses import VARIANTS, model_var, uq_loss
from .train_uq import attach_var_a, finalize_vars
from .uq_metrics import evaluate_uq_predictions, gaussian_nll
from .utils import get_logger, set_seed

log = get_logger()


class FeatureSANE(nn.Module):
    """MLP trunk + SANE mean/log-variance heads. `.trunk`+`.mu_head` are frozen
    together for the two-stage recipe (matching the image flagship)."""

    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.3):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(hidden // 2, 1)
        self.logvar_head = nn.Linear(hidden // 2, 1)

    def forward(self, x):
        f = self.trunk(x)
        return self.mu_head(f).squeeze(-1), self.logvar_head(f).squeeze(-1)


def _assemble(index: pd.DataFrame, which: str, dino_cache=None):
    """Merge index (labels/splits/var_a) with DINOv3 [+ spectral] features."""
    dino = pd.read_parquet(dino_cache or DINOV3_FEATURES)
    dcols = [c for c in dino.columns if c.startswith("d")]
    df = index.merge(dino, on="DHSID_EA", how="inner")
    cols = list(dcols)
    if which in ("dino+spec", "spec"):
        spec = pd.read_parquet(config.FEATURES_PARQUET)
        df = df.merge(spec, on="DHSID_EA", how="inner")
        scols = feature_names()
        cols = (scols if which == "spec" else dcols + scols)
    log.info("assembled %d clusters x %d features (%s)", len(df), len(cols), which)
    return df, cols


def train(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"featsane_{args.variant}_{args.features}"
    if args.tag:
        name += f"_{args.tag}"
    if args.freeze_mean:
        name += "_2stage"
    if args.beta != 0.5:
        name += f"_b{args.beta:g}"
    if args.seed != config.SEED:
        name += f"_s{args.seed}"
    log.info("run=%s device=%s", name, device)

    index = pd.read_parquet(config.INDEX_PARQUET)
    index = attach_var_a(index, args.target, args.s2_route)
    df, cols = _assemble(index, args.features, args.dino_cache)

    tr = df[df.split == "train"]
    ym, ys = float(tr[args.target].mean()), float(tr[args.target].std() + 1e-6)
    scaler = StandardScaler().fit(tr[cols].values)

    def tensors(split):
        g = df[df.split == split]
        if len(g) == 0:
            return None, g
        X = torch.tensor(scaler.transform(g[cols].values), dtype=torch.float32)
        y = torch.tensor((g[args.target].values - ym) / ys, dtype=torch.float32)
        va = torch.tensor(g["var_a"].values / ys ** 2, dtype=torch.float32)
        return (X, y, va), g

    (Xtr, ytr, vatr), gtr = tensors("train")
    va_pack, gva = tensors("val")
    te_pack, gte = tensors("test")
    dl = DataLoader(TensorDataset(Xtr, ytr, vatr), batch_size=args.batch_size,
                    shuffle=True, drop_last=True)

    model = FeatureSANE(len(cols), args.hidden, args.dropout).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log.info("initialised from %s", args.init_from)
    if args.freeze_mean:
        for p in model.trunk.parameters():
            p.requires_grad = False
        for p in model.mu_head.parameters():
            p.requires_grad = False
        log.info("two-stage: trunk + mu_head frozen; training logvar head")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def predict(pack, g):
        model.eval()
        if args.freeze_mean:                       # keep frozen BN stats fixed
            for m in model.trunk.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()
        X = pack[0].to(device)
        with torch.no_grad():
            mu, lv = model(X)
            ve = model_var(lv.float()).cpu().numpy()
            mu = mu.float().cpu().numpy()
        out = g[["DHSID_EA", "cname", "split", "year", "urban", "n_hh", "s2",
                 "var_a"]].copy()
        out["y_true"] = g[args.target].values
        out["y_pred"] = mu * ys + ym
        out["var_e"] = ve * ys ** 2
        return out

    best_sel, best_state, patience = -1e18, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.freeze_mean:
            for m in model.trunk.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()
        t0, running = time.time(), 0.0
        for xb, yb, vab in dl:
            xb, yb, vab = xb.to(device), yb.to(device), vab.to(device)
            opt.zero_grad(set_to_none=True)
            mu, lv = model(xb)
            loss = uq_loss(args.variant, mu, yb, vab, lv, beta=args.beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            running += loss.item() * len(xb)
        sched.step()

        vp = predict(va_pack, gva)
        vr2 = regression_metrics(vp.y_true, vp.y_pred)["r2_pearson"]
        if args.variant == "homo":
            sel = vr2
        else:
            vt = (vp.var_a if args.variant == "anchored"
                  else vp.var_e if args.variant == "learned"
                  else vp.var_a + vp.var_e)
            sel = -gaussian_nll(vp.y_true, vp.y_pred, vt)
        if sel > best_sel:
            best_sel, patience = sel, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break
        if ep % 5 == 0 or ep == 1:
            log.info("epoch %d loss=%.4f val_r2=%.4f (%.1fs)",
                     ep, running / len(Xtr), vr2, time.time() - t0)

    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "cols": cols,
                "variant": args.variant, "norm": {"y_mean": ym, "y_std": ys}},
               config.MODELS_DIR / f"{name}_{args.target}.pt")

    parts = [predict(p, g) for p, g in
             [(( Xtr, ytr, vatr), gtr), (va_pack, gva), (te_pack, gte)]
             if p is not None]
    preds = pd.concat(parts, ignore_index=True)
    homo_var = None
    if args.variant == "homo":
        v = preds[preds.split == "val"]
        homo_var = float(np.mean((v.y_true - v.y_pred) ** 2))
    preds = finalize_vars(preds, args.variant, homo_var)
    evaluate_predictions(preds[["DHSID_EA", "cname", "split",
                                "y_true", "y_pred"]].copy(), name, args.target)
    evaluate_uq_predictions(preds, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen-DINOv3 feature-space SANE")
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--features", default="dino+spec",
                    choices=["dino", "spec", "dino+spec"])
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--s2-route", default="prior",
                    choices=["prior", "fixed1", "dhs"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dino-cache", default=None,
                    help="alternate DINOv3 feature cache (mean-pool, 7B, etc.)")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--freeze-mean", action="store_true", default=False)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
