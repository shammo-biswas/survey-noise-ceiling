"""
Hybrid SANE: frozen DINOv3-SAT RGB embedding  +  a TRAINED spectral CNN on the
non-RGB Landsat bands (SWIR1, SWIR2, TEMP, NIR, NIGHTLIGHTS -- the bands, incl.
nightlights, that DINOv3's RGB pretraining never saw) -> fused -> SANE mean and
model-variance heads. This is the principled version of the hybrid design: the
foundation model contributes visual/texture priors from 493M images; the small
spectral branch learns the multispectral signal that actually drives wealth.

Only the spectral CNN + fusion + heads train; DINOv3 stays frozen (features read
from the cache). Same anchored heteroscedastic loss, beta-NLL, two-stage recipe,
and evaluation pipeline as the rest of the paper -> feeds Table 1 / recalibrate.

Usage (after src.dinov3_features):
    python -m src.train_uq_hybrid --variant anchored --tag flag           # stage 1: mean
    python -m src.train_uq_hybrid --variant both --tag flag --freeze-mean \
        --init-from outputs/models/hybridsane_anchored_flag_asset_index.pt --epochs 20
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import config
from .dinov3_features import DINOV3_FEATURES
from .evaluate import evaluate_predictions, regression_metrics
from .losses import VARIANTS, model_var, uq_loss
from .train_uq import attach_var_a, finalize_vars
from .uq_metrics import evaluate_uq_predictions, gaussian_nll
from .utils import get_logger, load_json, load_npz, set_seed

log = get_logger()

SPEC_BANDS = [3, 4, 5, 6, 7]   # SWIR1, SWIR2, TEMP, NIR, NIGHTLIGHTS (non-RGB)


class HybridDataset(Dataset):
    """Returns (spectral image, frozen DINOv3 vector, y_z, var_a_z, idx)."""

    def __init__(self, df, split, target, crop, train_aug, band_mean, band_std,
                 y_mean, y_std, dino_arr, dino_pos):
        self.df = df[df.split == split].reset_index(drop=True)
        self.target, self.crop, self.train_aug = target, crop, train_aug
        self.bm = np.asarray(band_mean, np.float32)[SPEC_BANDS][:, None, None]
        self.bs = np.asarray(band_std, np.float32)[SPEC_BANDS][:, None, None]
        self.ym, self.ys = y_mean, y_std
        self.dino_arr, self.dino_pos = dino_arr, dino_pos

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = load_npz(row["npz_path"])[SPEC_BANDS]
        _, h, w = x.shape
        c = self.crop
        if h > c:
            if self.train_aug:
                t, l = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
            else:
                t = l = (h - c) // 2
            x = x[:, t:t + c, l:l + c]
        x = (x - self.bm) / self.bs
        if self.train_aug:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :]
        x = np.ascontiguousarray(x)
        dino = self.dino_arr[self.dino_pos[row["DHSID_EA"]]]
        y = (float(row[self.target]) - self.ym) / self.ys
        va = float(row["var_a"]) / self.ys ** 2
        return (torch.from_numpy(x), torch.from_numpy(dino),
                torch.tensor(y, dtype=torch.float32),
                torch.tensor(va, dtype=torch.float32), i)


class HybridSANE(nn.Module):
    def __init__(self, dino_dim, spec_dim=128, hidden=512, dropout=0.3):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Conv2d(len(SPEC_BANDS), 32, 3, 2, 1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, spec_dim),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Linear(dino_dim + spec_dim, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(hidden // 2, 1)
        self.logvar_head = nn.Linear(hidden // 2, 1)

    def mean_params(self):        # for two-stage freeze
        return list(self.spectral.parameters()) + list(self.fuse.parameters()) \
            + list(self.mu_head.parameters())

    def forward(self, img, dino):
        f = self.fuse(torch.cat([dino, self.spectral(img)], dim=1))
        return self.mu_head(f).squeeze(-1), self.logvar_head(f).squeeze(-1)


def _dino_lookup():
    d = pd.read_parquet(DINOV3_FEATURES)
    cols = [c for c in d.columns if c.startswith("d")]
    arr = d[cols].values.astype(np.float32)
    pos = {k: i for i, k in enumerate(d["DHSID_EA"].values)}
    return arr, pos, len(cols)


def train(args) -> None:
    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"hybridsane_{args.variant}"
    if args.tag:
        name += f"_{args.tag}"
    if args.freeze_mean:
        name += "_2stage"
    if args.seed != config.SEED:
        name += f"_s{args.seed}"
    log.info("run=%s device=%s", name, dev)

    index = attach_var_a(pd.read_parquet(config.INDEX_PARQUET), args.target,
                         args.s2_route)
    dino_arr, dino_pos, ddim = _dino_lookup()
    index = index[index["DHSID_EA"].isin(dino_pos)].reset_index(drop=True)

    stats = load_json(config.NORM_STATS_JSON)
    tr = index[index.split == "train"]
    ym, ys = float(tr[args.target].mean()), float(tr[args.target].std() + 1e-6)

    def loader(split, shuffle):
        ds = HybridDataset(index, split, args.target, 224, shuffle,
                           stats["mean"], stats["std"], ym, ys, dino_arr, dino_pos)
        if len(ds) == 0:
            return None, ds
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, pin_memory=True,
                          drop_last=shuffle), ds

    tr_dl, tr_ds = loader("train", True)
    va_dl, va_ds = loader("val", False)
    te_dl, te_ds = loader("test", False)
    log.info("train=%d val=%d test=%d (dino dim %d)", len(tr_ds), len(va_ds),
             len(te_ds), ddim)

    model = HybridSANE(ddim, dropout=args.dropout).to(dev)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=dev,
                                         weights_only=False)["state_dict"])
        log.info("initialised from %s", args.init_from)
    if args.freeze_mean:
        for p in model.mean_params():
            p.requires_grad = False
        log.info("two-stage: spectral+fuse+mu frozen; training logvar head")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    @torch.no_grad()
    def predict(dl, ds):
        model.eval()
        n = len(ds)
        mu = np.zeros(n)
        ve = np.zeros(n)
        for img, dino, _, _, idx in dl:
            img, dino = img.to(dev), dino.to(dev)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                m, lv = model(img, dino)
            ii = idx.numpy()
            mu[ii] = m.float().cpu().numpy()
            ve[ii] = model_var(lv.float()).cpu().numpy()
        g = ds.df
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
            for m in model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.eval()
        t0, running = time.time(), 0.0
        for img, dino, y, va, _ in tr_dl:
            img, dino, y, va = img.to(dev), dino.to(dev), y.to(dev), va.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=scaler.is_enabled()):
                mu, lv = model(img, dino)
                loss = uq_loss(args.variant, mu, y, va, lv, beta=args.beta)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(y)
        sched.step()

        vp = predict(va_dl, va_ds)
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
        log.info("epoch %d loss=%.4f val_r2=%.4f (%.0fs)",
                 ep, running / len(tr_ds), vr2, time.time() - t0)

    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "variant": args.variant,
                "norm": {"y_mean": ym, "y_std": ys}},
               config.MODELS_DIR / f"{name}_{args.target}.pt")

    parts = [predict(dl, ds) for dl, ds in
             [(tr_dl, tr_ds), (va_dl, va_ds), (te_dl, te_ds)] if dl is not None]
    preds = pd.concat(parts, ignore_index=True)
    hv = None
    if args.variant == "homo":
        v = preds[preds.split == "val"]
        hv = float(np.mean((v.y_true - v.y_pred) ** 2))
    preds = finalize_vars(preds, args.variant, hv)
    evaluate_predictions(preds[["DHSID_EA", "cname", "split",
                                "y_true", "y_pred"]].copy(), name, args.target)
    evaluate_uq_predictions(preds, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hybrid DINOv3 + spectral-CNN SANE")
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--s2-route", default="prior", choices=["prior", "fixed1", "dhs"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--freeze-mean", action="store_true", default=False)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
