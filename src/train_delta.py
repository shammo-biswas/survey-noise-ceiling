"""
The change task: predict dy = asset_index(t2) - asset_index(t1) from the two
images, with compounded survey noise  var_a(dy) = s1^2/n1 + s2^2/n2.

Modes:
  (default)            train SiameseDeltaNet with --variant homo/learned/
                       anchored/both (same loss ablation as the level task)
  --diff-of-levels CK  no training: run a level checkpoint on both images and
                       difference the predictions (naive baseline 10);
                       var_e = var_e1 + var_e2.

Splits: --split-by time (default; later-survey year <= 2012 train, 2013-2014
val, >= 2015 test) or country (official SustainBench split).

Evaluation: shared accuracy metrics + full UQ report + per-sensor-era
(dmsp/viirs/cross) and per-decade breakdown csv.

Usage (after `python -m src.pairing --mode delta-nn` and src.repeated_surveys):
    python -m src.train_delta --variant both --epochs 20
    python -m src.train_delta --variant homo
    python -m src.train_delta --diff-of-levels outputs/models/uq_both_asset_index.pt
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
from .dataset import PairImageDataset
from .evaluate import evaluate_predictions, regression_metrics
from .losses import VARIANTS, model_var, uq_loss
from .models import HeteroResNet, SiameseDeltaNet
from .uq_metrics import evaluate_uq_predictions, gaussian_nll, uq_metrics
from .utils import get_logger, load_json, set_seed

log = get_logger()


def load_pairs(route: str, split_by: str) -> pd.DataFrame:
    pairs = pd.read_parquet(config.OUTPUT_DIR / f"pairs_delta-{route}.parquet")
    pairs = pairs[(pairs["npz_path1"] != "") & (pairs["npz_path2"] != "")]
    pairs = pairs.copy()
    pairs["split"] = pairs[f"split_{split_by}"]
    pairs = pairs[pairs["split"].notna()]

    est_path = config.OUTPUT_DIR / "s2_estimates.json"
    if est_path.exists():
        est = load_json(est_path)
        s2g, groups = est["s2_global"], est.get("groups", {})
    else:
        log.warning("no s2_estimates.json; using S2_PRIOR")
        s2g, groups = config.S2_PRIOR, {}
    keys = pairs["urban"].astype(str).str.upper().str[0]
    s2 = keys.map(lambda k: groups.get(k, s2g)).values
    pairs["var_a_delta"] = s2 / pairs["n1"].values + s2 / pairs["n2"].values
    pairs["year"] = pairs["year2"]           # for subgroup breakdowns
    log.info("pairs=%d  split counts: %s  mean var_a(dy)=%.4f",
             len(pairs), pairs["split"].value_counts().to_dict(),
             pairs["var_a_delta"].mean())
    return pairs.reset_index(drop=True)


def _norm(pairs: pd.DataFrame):
    stats = load_json(config.NORM_STATS_JSON)
    tr = pairs[pairs["split"] == "train"]
    if len(tr) == 0:
        tr = pairs
    dy_mean = float(tr["dy"].mean())
    dy_std = float(tr["dy"].std() + 1e-6)
    return stats["mean"], stats["std"], dy_mean, dy_std


def _loader(pairs, split, cfg, norm, shuffle, max_n=None):
    bm, bs, dm, dstd = norm
    if max_n is not None and split == "train":
        g = pairs[pairs["split"] == split]
        keep = g.sample(min(max_n, len(g)), random_state=config.SEED).index
        pairs = pairs[(pairs["split"] != split) | pairs.index.isin(keep)]
    ds = PairImageDataset(pairs, split, cfg.bands, cfg.crop_size,
                          train_aug=(split == "train" and shuffle),
                          band_mean=bm, band_std=bs, dy_mean=dm, dy_std=dstd)
    if len(ds) == 0:
        return None, ds
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                    num_workers=cfg.num_workers, pin_memory=True,
                    drop_last=(split == "train" and shuffle))
    return dl, ds


@torch.no_grad()
def _predict(model, dl, ds, device, dm, dstd):
    model.eval()
    n = len(ds)
    mu = np.zeros(n)
    ve = np.zeros(n)
    for x1, x2, _, _, idx in dl:
        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type,
                            enabled=(device.type == "cuda")):
            m_o, lv_o = model(x1, x2)
        ii = idx.numpy()
        mu[ii] = m_o.float().cpu().numpy()
        ve[ii] = model_var(lv_o.float()).cpu().numpy()
    df = ds.df.copy()
    df["y_true"] = df["dy"].values
    df["y_pred"] = mu * dstd + dm
    df["var_e"] = ve * dstd ** 2
    df["var_a"] = df["var_a_delta"].values
    return df


def finalize(df: pd.DataFrame, variant: str, homo_var: float | None = None):
    df = df.copy()
    if variant == "homo":
        df["var_e"] = float(homo_var)
        df["var_a"] = 0.0
    elif variant == "learned":
        df["var_a"] = 0.0
    elif variant == "anchored":
        df["var_e"] = 0.0
    df["var_tot"] = df["var_a"] + df["var_e"]
    return df


def era_breakdown(preds: pd.DataFrame, name: str) -> None:
    rows = []
    te = preds[preds["split"] == "test"]
    for col, groups in [("era", te.groupby("era")),
                        ("decade", te.groupby(te["year2"] // 10 * 10))]:
        for k, g in groups:
            if len(g) < 30:
                continue
            m = uq_metrics(g["y_true"], g["y_pred"], g["var_tot"])
            m["group"] = f"{col}={k}"
            rows.append(m)
    if rows:
        out = config.METRICS_DIR / f"{name}_test_era_breakdown.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        log.info("wrote %s", out)


PRED_COLS = ["DHSID_EA1", "DHSID_EA2", "cname", "urban", "split", "era",
             "year1", "year2", "year", "n1", "n2", "y1", "y2",
             "y_true", "y_pred", "var_a", "var_e"]


def diff_of_levels(args, pairs, norm, device) -> None:
    """Baseline 10: difference two level predictions from a level ckpt."""
    ck = torch.load(args.diff_of_levels, map_location=device,
                    weights_only=False)
    cfg = config.CNN
    model = HeteroResNet(ck["cfg"]["backbone"],
                         in_ch=len(ck["cfg"]["bands"])).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ym, ys = ck["norm"]["y_mean"], ck["norm"]["y_std"]
    bm, bs = ck["norm"]["band_mean"], ck["norm"]["band_std"]
    variant = ck.get("variant", "homo")

    parts = []
    for split in ["train", "val", "test"]:
        ds = PairImageDataset(pairs, split, ck["cfg"]["bands"],
                              ck["cfg"]["crop_size"], False, bm, bs, 0.0, 1.0)
        if len(ds) == 0:
            continue
        dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True)
        n = len(ds)
        mu = np.zeros(n)
        ve = np.zeros(n)
        with torch.no_grad():
            for x1, x2, _, _, idx in tqdm(dl, desc=f"diff-of-levels {split}"):
                x1 = x1.to(device, non_blocking=True)
                x2 = x2.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type,
                                    enabled=(device.type == "cuda")):
                    m1, lv1 = model(x1)
                    m2, lv2 = model(x2)
                ii = idx.numpy()
                mu[ii] = (m2 - m1).float().cpu().numpy() * ys
                ve[ii] = (model_var(lv1.float()) + model_var(lv2.float())
                          ).cpu().numpy() * ys ** 2
        df = ds.df.copy()
        df["y_true"] = df["dy"].values
        df["y_pred"] = mu
        df["var_e"] = ve
        df["var_a"] = df["var_a_delta"].values
        parts.append(df)
    preds = pd.concat(parts, ignore_index=True)
    if variant in ("homo", "anchored"):    # no usable learned head
        v = preds[preds["split"] == "val"]
        resid = float(np.mean((v["y_true"] - v["y_pred"]) ** 2))
        preds["var_e"] = max(resid - preds["var_a"].mean(), 1e-4)
    preds["var_tot"] = preds["var_a"] + preds["var_e"]
    name = f"delta_difflevels_{variant}"
    preds_out = preds[[c for c in PRED_COLS + ["var_tot"] if c in preds]]
    evaluate_predictions(preds_out.rename(columns={"DHSID_EA1": "DHSID_EA"})
                         [["DHSID_EA", "cname", "split", "y_true", "y_pred"]]
                         .copy(), name, "delta_" + config.TARGET)
    evaluate_uq_predictions(preds_out, name)
    era_breakdown(preds, name)


def train(args) -> None:
    set_seed(args.seed)
    cfg = config.CNN
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.backbone = args.backbone
    cfg.num_workers = args.workers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = load_pairs(args.route, args.split_by)
    norm = _norm(pairs)
    bm, bs, dm, dstd = norm

    if args.diff_of_levels:
        diff_of_levels(args, pairs, norm, device)
        return

    name = f"delta_{args.variant}_{args.route}_{args.split_by}"
    if args.seed != config.SEED:
        name += f"_s{args.seed}"
    log.info("run=%s device=%s", name, device)

    tr_dl, tr_ds = _loader(pairs, "train", cfg, norm, True, args.max_train)
    va_dl, va_ds = _loader(pairs, "val", cfg, norm, False)
    te_dl, te_ds = _loader(pairs, "test", cfg, norm, False)
    log.info("pairs train=%d val=%d test=%d", len(tr_ds), len(va_ds), len(te_ds))
    if tr_dl is None or va_dl is None:
        raise SystemExit("empty train or val pair split")

    model = SiameseDeltaNet(cfg.backbone, in_ch=len(cfg.bands),
                            pretrained=cfg.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")

    best_sel, best_state, patience = -1e18, None, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        pbar = tqdm(tr_dl, desc=f"[{name}] epoch {ep}/{cfg.epochs}")
        for x1, x2, y, va_z, _ in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            va_z = va_z.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                enabled=scaler.is_enabled()):
                mu, lv = model(x1, x2)
                loss = uq_loss(args.variant, mu, y, va_z, lv, beta=args.beta)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(y)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()

        vp = _predict(model, va_dl, va_ds, device, dm, dstd)
        vr2 = regression_metrics(vp["y_true"], vp["y_pred"])["r2_pearson"]
        if args.variant == "homo":
            sel = vr2
            log.info("epoch %d loss=%.4f val_r2=%.4f (%.0fs)",
                     ep, running / len(tr_ds), vr2, time.time() - t0)
        else:
            vt = (vp["var_a"] if args.variant == "anchored"
                  else vp["var_e"] if args.variant == "learned"
                  else vp["var_a"] + vp["var_e"])
            vnll = gaussian_nll(vp["y_true"], vp["y_pred"], vt)
            sel = -vnll
            log.info("epoch %d loss=%.4f val_r2=%.4f val_nll=%.4f (%.0fs)",
                     ep, running / len(tr_ds), vr2, vnll, time.time() - t0)
        if sel > best_sel:
            best_sel, patience = sel, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.early_stop_patience:
                log.info("early stop at epoch %d", ep)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg),
                "variant": args.variant,
                "norm": {"band_mean": bm, "band_std": bs,
                         "dy_mean": dm, "dy_std": dstd}},
               config.MODELS_DIR / f"{name}.pt")

    parts = []
    for dl, ds in [(tr_dl, tr_ds), (va_dl, va_ds), (te_dl, te_ds)]:
        if dl is not None:
            parts.append(_predict(model, dl, ds, device, dm, dstd))
    preds = pd.concat(parts, ignore_index=True)
    homo_var = None
    if args.variant == "homo":
        v = preds[preds["split"] == "val"]
        homo_var = float(np.mean((v["y_true"] - v["y_pred"]) ** 2))
    preds = finalize(preds, args.variant, homo_var)
    preds_out = preds[[c for c in PRED_COLS + ["var_tot"] if c in preds]]
    evaluate_predictions(preds_out.rename(columns={"DHSID_EA1": "DHSID_EA"})
                         [["DHSID_EA", "cname", "split", "y_true", "y_pred"]]
                         .copy(), name, "delta_" + config.TARGET)
    evaluate_uq_predictions(preds_out, name)
    era_breakdown(preds, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Siamese bi-temporal change model")
    ap.add_argument("--variant", default="both", choices=list(VARIANTS))
    ap.add_argument("--route", default="nn", choices=["nn", "grid"])
    ap.add_argument("--split-by", default="time", choices=["time", "country"])
    ap.add_argument("--diff-of-levels", default=None,
                    help="path to a level ckpt: run baseline 10 instead of training")
    ap.add_argument("--epochs", type=int, default=config.CNN.epochs)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--backbone", default=config.CNN.backbone)
    ap.add_argument("--workers", type=int, default=config.CNN.num_workers)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--beta", type=float, default=0.5,
                    help="beta-NLL weighting (0=plain NLL, 0.5=default)")
    ap.add_argument("--max-train", type=int, default=None)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
