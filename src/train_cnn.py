"""
Step 5 -- deep baseline: multispectral ResNet regression.

Trains MultispectralResNet on the 8-band images with the SustainBench protocol:
fit on train countries, early-stop / model-select on val r2, report on test.
Uses mixed precision and de-normalises predictions before metrics.

Usage:
    python -m src.train_cnn
    python -m src.train_cnn --epochs 20 --batch-size 96 --backbone resnet50
    python -m src.train_cnn --max-train 5000   # quick smoke run
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import ClusterImageDataset, make_norm
from .evaluate import evaluate_predictions
from .models import MultispectralResNet
from .utils import get_logger, set_seed

log = get_logger()


def _loader(index, split, target, cfg, norm, shuffle, max_n=None):
    bm, bs, ym, ys = norm
    if max_n is not None and split == "train":
        idx = index[index["split"] == split]
        keep = idx.sample(min(max_n, len(idx)), random_state=config.SEED)["DHSID_EA"]
        index = index[(index["split"] != split) | index["DHSID_EA"].isin(keep)]
    ds = ClusterImageDataset(index, split, target, cfg.bands, cfg.crop_size,
                             train_aug=(split == "train" and shuffle),
                             band_mean=bm, band_std=bs, y_mean=ym, y_std=ys)
    if len(ds) == 0:
        return None, ds
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                    num_workers=cfg.num_workers, pin_memory=True,
                    drop_last=(split == "train" and shuffle))
    return dl, ds


@torch.no_grad()
def _predict(model, dl, ds, device, ym, ys):
    model.eval()
    preds = np.zeros(len(ds), dtype=np.float32)
    for x, _, idx in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            out = model(x).float().cpu().numpy()
        preds[idx.numpy()] = out
    preds = preds * ys + ym                                    # de-normalise
    df = ds.df.copy()
    df["y_true"] = df[ds.target].values
    df["y_pred"] = preds
    return df[["DHSID_EA", "cname", "split", "y_true", "y_pred"]]


def train(args) -> None:
    set_seed()
    cfg = config.CNN
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.backbone = args.backbone
    cfg.num_workers = args.workers
    if not args.use_nightlights:
        cfg.bands = [b for b in cfg.bands if b != config.NIGHTLIGHTS_BAND]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device=%s  backbone=%s  bands=%s", device, cfg.backbone, cfg.bands)

    index = pd.read_parquet(config.INDEX_PARQUET)
    norm = make_norm(index, args.target)
    bm, bs, ym, ys = norm
    log.info("target norm: mean=%.4f std=%.4f", ym, ys)

    tr_dl, tr_ds = _loader(index, "train", args.target, cfg, norm, True, args.max_train)
    va_dl, va_ds = _loader(index, "val", args.target, cfg, norm, False)
    te_dl, te_ds = _loader(index, "test", args.target, cfg, norm, False)
    log.info("train=%d val=%d test=%d", len(tr_ds), len(va_ds), len(te_ds))
    if tr_dl is None:
        log.error("no training data -- extract more archives first")
        return

    model = MultispectralResNet(cfg.backbone, in_ch=len(cfg.bands),
                                pretrained=cfg.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")
    loss_fn = torch.nn.SmoothL1Loss()

    best_val, best_state, patience = -1e9, None, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        pbar = tqdm(tr_dl, desc=f"epoch {ep}/{cfg.epochs}")
        for x, y, _ in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(x)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()
        train_loss = running / len(tr_ds)

        # validation selection metric
        if va_dl is not None:
            from .evaluate import regression_metrics
            vp = _predict(model, va_dl, va_ds, device, ym, ys)
            vr2 = regression_metrics(vp["y_true"], vp["y_pred"])["r2_pearson"]
            log.info("epoch %d  train_loss=%.4f  val_r2=%.4f  (%.0fs)",
                     ep, train_loss, vr2, time.time() - t0)
            sel = vr2
        else:
            sel = -train_loss
            log.info("epoch %d  train_loss=%.4f  (no val split)  (%.0fs)",
                     ep, train_loss, time.time() - t0)

        if sel > best_val:
            best_val, best_state, patience = sel, {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }, 0
        else:
            patience += 1
            if patience >= cfg.early_stop_patience:
                log.info("early stopping at epoch %d (best val=%.4f)", ep, best_val)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = config.MODELS_DIR / f"cnn_{cfg.backbone}_{args.target}.pt"
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg),
                "norm": {"band_mean": bm, "band_std": bs, "y_mean": ym, "y_std": ys}},
               ckpt)
    log.info("saved checkpoint -> %s", ckpt)

    name = f"cnn_{cfg.backbone}"
    parts = []
    for dl, ds in [(tr_dl, tr_ds), (va_dl, va_ds), (te_dl, te_ds)]:
        if dl is not None:
            parts.append(_predict(model, dl, ds, device, ym, ys))
    evaluate_predictions(pd.concat(parts, ignore_index=True), name, args.target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train multispectral ResNet")
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--epochs", type=int, default=config.CNN.epochs)
    ap.add_argument("--batch-size", type=int, default=config.CNN.batch_size)
    ap.add_argument("--backbone", default=config.CNN.backbone)
    ap.add_argument("--workers", type=int, default=config.CNN.num_workers)
    ap.add_argument("--max-train", type=int, default=None,
                    help="cap #train clusters (quick smoke runs)")
    ap.add_argument("--no-nightlights", dest="use_nightlights",
                    action="store_false", default=True)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
