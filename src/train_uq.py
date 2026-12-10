"""
Train the heteroscedastic level model with the n-anchored loss + ablations.

Variants (the core ablation of the paper):
    homo      -- MSE, constant sigma fitted post hoc on val residuals
    learned   -- Kendall-Gal learned variance head only         (baseline 9's head)
    anchored  -- OURS: fixed survey-design variance s^2/n only
    both      -- OURS (full): var = s^2/n + learned var_e

Also provides:
    --seed K            for the 5-seed deep ensemble (combine with src.ensembles)
    --mc-dropout T      T stochastic forward passes at eval time; the spread is
                        added to var_e (baseline 9 = `learned` + this flag)
    --s2-route          prior (default; needs outputs/s2_estimates.json from
                        src.repeated_surveys), fixed1 (s^2 = 1), dhs (microdata)

Model selection: best val NLL (probabilistic variants) / val r^2 (homo).
Predictions parquet gets var_a / var_e / var_tot in ORIGINAL label units.

Usage:
    python -m src.train_uq --variant both --epochs 20
    python -m src.train_uq --variant learned --mc-dropout 30
    for s in 1 2 3 4 5; do python -m src.train_uq --variant both --seed $s; done
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import ClusterImageUQDataset, make_norm
from .evaluate import evaluate_predictions, regression_metrics
from .losses import (VARIANTS, gls_survey_loss, model_var, total_var, uq_loss)
from .models import HeteroFM, HeteroResNet


def _is_fm(backbone: str) -> bool:
    return backbone.startswith(("vit_", "fm:", "eva_", "deit", "swin"))


def build_model(backbone: str, in_ch: int, pretrained: bool,
                fm_ckpt: str | None):
    """Pick the ResNet or the foundation-model (timm ViT) trunk. Both expose
    the same (mu, raw_logvar) interface + .backbone/.mu_head for the recipe."""
    if _is_fm(backbone):
        name = backbone[3:] if backbone.startswith("fm:") else backbone
        return HeteroFM(name, ckpt=fm_ckpt, in_ch=in_ch, pretrained=pretrained)
    return HeteroResNet(backbone, in_ch=in_ch, pretrained=pretrained)
from .noise_model import attach_n, load_s2_dhs, s2_for, sigma_a2
from .uq_metrics import evaluate_uq_predictions, gaussian_nll
from .utils import get_logger, load_json, set_seed, survey_from_dhsid

log = get_logger()


def _freeze_bn_stats(model: torch.nn.Module) -> None:
    """Keep ImageNet BatchNorm running stats (domain-generalisation trick:
    BN stats adapting to train-country appearance hurt held-out countries)."""
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


class EMA:
    """Exponential moving average of model weights; evaluated instead of the
    raw weights. Smooths the val oscillation under country shift and usually
    buys 1-2 r2 points for free."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for e, p in zip(self.model.state_dict().values(),
                        model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


class SurveyBatchSampler(torch.utils.data.Sampler):
    """Batches composed of a few contiguous per-survey chunks, so the GLS loss
    sees >1 cluster per survey group in every batch."""

    def __init__(self, survey_ids, batch_size: int, chunk: int = 16,
                 seed: int = config.SEED):
        self.surveys = {}
        for pos, s in enumerate(survey_ids):
            self.surveys.setdefault(s, []).append(pos)
        self.batch_size = batch_size
        self.chunk = chunk
        self.rng = np.random.default_rng(seed)
        self.n = len(survey_ids)

    def __iter__(self):
        chunks = []
        for pos_list in self.surveys.values():
            pos = self.rng.permutation(pos_list)
            chunks += [pos[i:i + self.chunk].tolist()
                       for i in range(0, len(pos), self.chunk)]
        self.rng.shuffle(chunks)
        batch = []
        for c in chunks:
            batch += c
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        # drop the ragged tail (train only)

    def __len__(self):
        return self.n // self.batch_size


def attach_var_a(index: pd.DataFrame, target: str, s2_route: str) -> pd.DataFrame:
    """Add n_hh, s2, var_a (original label units) to the index."""
    index = attach_n(index, target)
    if s2_route == "fixed1":
        s2 = np.full(len(index), 1.0)
    elif s2_route == "dhs":
        s2 = load_s2_dhs(index)
    else:  # prior
        est_path = config.OUTPUT_DIR / "s2_estimates.json"
        if est_path.exists():
            est = load_json(est_path)
            s2 = s2_for(index, est["s2_global"], est.get("groups"))
        else:
            log.warning("no s2_estimates.json (run src.repeated_surveys); "
                        "falling back to S2_PRIOR=%.2f", config.S2_PRIOR)
            s2 = np.full(len(index), config.S2_PRIOR)
    index = index.copy()
    index["s2"] = s2
    index["var_a"] = sigma_a2(index, s2)
    log.info("var_a: mean=%.4f  median n=%.0f  (route=%s)",
             index["var_a"].mean(), index["n_hh"].median(), s2_route)
    return index


def _loader(index, split, target, cfg, norm, shuffle, max_n=None):
    bm, bs, ym, ys = norm
    if max_n is not None and split == "train":
        idx = index[index["split"] == split]
        keep = idx.sample(min(max_n, len(idx)), random_state=config.SEED)["DHSID_EA"]
        index = index[(index["split"] != split) | index["DHSID_EA"].isin(keep)]
    ds = ClusterImageUQDataset(index, split, target, cfg.bands, cfg.crop_size,
                               train_aug=(split == "train" and shuffle),
                               band_mean=bm, band_std=bs, y_mean=ym, y_std=ys)
    if len(ds) == 0:
        return None, ds
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                    num_workers=cfg.num_workers, pin_memory=True,
                    drop_last=(split == "train" and shuffle))
    return dl, ds


@torch.no_grad()
def _predict(model, dl, ds, device, ym, ys, mc_dropout: int = 0):
    """Returns df with y_pred, var_e (learned [+ MC spread]), all ORIGINAL units."""
    model.eval()
    n = len(ds)
    mu = np.zeros(n, dtype=np.float64)
    ve = np.zeros(n, dtype=np.float64)
    if mc_dropout > 0:
        # enable dropout layers only
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
        mus = np.zeros((mc_dropout, n), dtype=np.float64)
    for x, _, _, idx in dl:
        x = x.to(device, non_blocking=True)
        ii = idx.numpy()
        with torch.autocast(device_type=device.type,
                            enabled=(device.type == "cuda")):
            if mc_dropout > 0:
                outs, vars_ = [], []
                for t in range(mc_dropout):
                    m_t, lv_t = model(x)
                    outs.append(m_t.float().cpu().numpy())
                    vars_.append(model_var(lv_t.float()).cpu().numpy())
                outs = np.stack(outs)
                mus[:, ii] = outs
                mu[ii] = outs.mean(0)
                ve[ii] = np.stack(vars_).mean(0) + outs.var(0)
            else:
                m_o, lv_o = model(x)
                mu[ii] = m_o.float().cpu().numpy()
                ve[ii] = model_var(lv_o.float()).cpu().numpy()
    df = ds.df.copy()
    df["y_true"] = df[ds.target].values
    df["y_pred"] = mu * ys + ym
    df["var_e"] = ve * ys ** 2
    keep = ["DHSID_EA", "cname", "split", "year", "urban", "n_hh", "s2",
            "var_a", "y_true", "y_pred", "var_e"]
    return df[[c for c in keep if c in df.columns]]


def finalize_vars(df: pd.DataFrame, variant: str,
                  homo_var: float | None = None) -> pd.DataFrame:
    """Set var_tot per variant; zero out unused components for clarity."""
    df = df.copy()
    if variant == "homo":
        df["var_e"] = float(homo_var)
        df["var_tot"] = float(homo_var)
        df["var_a"] = 0.0
    elif variant == "learned":
        df["var_tot"] = df["var_e"]
        df["var_a"] = 0.0
    elif variant == "anchored":
        df["var_e"] = 0.0
        df["var_tot"] = df["var_a"]
    else:  # both
        df["var_tot"] = df["var_a"] + df["var_e"]
    return df


def train(args) -> None:
    set_seed(args.seed)
    cfg = config.CNN
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.backbone = args.backbone
    cfg.num_workers = args.workers
    if not args.use_nightlights:
        cfg.bands = [b for b in cfg.bands if b != config.NIGHTLIGHTS_BAND]
    if _is_fm(cfg.backbone):
        cfg.crop_size = 224          # ViT patch grid is fixed at 224

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"uq_{args.variant}"
    if args.target != "asset_index":        # tag non-default targets so multi-
        name += f"_{args.target}"           # task runs never overwrite asset
    if _is_fm(cfg.backbone):
        tag = cfg.backbone.split(":")[-1].split("_")[0]
        name += f"_fm-{tag}" + ("-satmae" if args.fm_ckpt else "-in1k")
    if args.s2_route != "prior":
        name += f"_{args.s2_route}"
    if not args.use_nightlights:
        name += "_nonl"
    if args.backbone not in ("resnet18",) and not _is_fm(args.backbone):
        name += f"_{args.backbone}"          # FM already tagged above
    if args.mc_dropout:
        name += f"_mcdo{args.mc_dropout}"
    if args.beta != 0.5:
        name += f"_b{args.beta:g}"
    if args.survey_effect:
        if args.variant != "both":
            raise SystemExit("--survey-effect requires --variant both")
        name += "_gls"
    if args.lr is not None:
        cfg.lr = args.lr
        name += f"_lr{args.lr:g}"
    if args.wd is not None:
        cfg.weight_decay = args.wd
        name += f"_wd{args.wd:g}"
    if config.DEFF != 1.0:
        name += f"_deff{config.DEFF:g}"
    if args.ema > 0:
        name += "_ema"
    if args.freeze_bn:
        name += "_fbn"
    if args.freeze_mean:
        name += "_2stage"
    if args.seed != config.SEED:
        name += f"_s{args.seed}"
    log.info("run=%s  device=%s  variant=%s", name, device, args.variant)

    index = pd.read_parquet(config.INDEX_PARQUET)
    index = attach_var_a(index, args.target, args.s2_route)
    norm = make_norm(index, args.target)
    bm, bs, ym, ys = norm

    tr_dl, tr_ds = _loader(index, "train", args.target, cfg, norm, True,
                           args.max_train)
    va_dl, va_ds = _loader(index, "val", args.target, cfg, norm, False)
    te_dl, te_ds = _loader(index, "test", args.target, cfg, norm, False)
    log.info("train=%d val=%d test=%d", len(tr_ds), len(va_ds), len(te_ds))

    surveys_arr = None
    if args.survey_effect:
        surveys_arr = np.array([survey_from_dhsid(d)
                                for d in tr_ds.df["DHSID_EA"]])
        sampler = SurveyBatchSampler(surveys_arr, cfg.batch_size,
                                     seed=args.seed)
        tr_dl = DataLoader(tr_ds, batch_sampler=sampler,
                           num_workers=cfg.num_workers, pin_memory=True)
        log.info("survey-effect GLS: %d surveys in train",
                 len(set(surveys_arr)))

    model = build_model(cfg.backbone, len(cfg.bands), cfg.pretrained,
                        args.fm_ckpt).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device,
                        weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log.info("initialised from %s", args.init_from)
    if args.freeze_mean:
        # two-stage recipe: keep the best mean predictor, fit only the
        # variance head (calibration cannot degrade accuracy by construction)
        for p in model.backbone.parameters():
            p.requires_grad = False
        for p in model.mu_head.parameters():
            p.requires_grad = False
        log.info("two-stage: backbone + mu_head frozen; training logvar head")
    raw_omega = torch.nn.Parameter(torch.tensor(-2.0, device=device))
    params = [p for p in model.parameters() if p.requires_grad] \
        + ([raw_omega] if args.survey_effect else [])
    opt = torch.optim.AdamW(params, lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")
    ema = EMA(model, args.ema) if args.ema > 0 else None

    best_sel, best_state, patience = -1e18, None, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        if args.freeze_bn or args.freeze_mean:
            # freeze_mean MUST also freeze BN running stats, or the frozen
            # mean head's features drift and its accuracy is destroyed
            _freeze_bn_stats(model)
        if args.warmup_frozen > 0 and not args.freeze_mean:
            frozen = ep <= args.warmup_frozen
            for p in model.backbone.parameters():
                p.requires_grad = not frozen
            if ep == args.warmup_frozen + 1:
                log.info("warmup done -- backbone unfrozen")
        t0, running = time.time(), 0.0
        pbar = tqdm(tr_dl, desc=f"[{name}] epoch {ep}/{cfg.epochs}")
        for x, y, va_z, bidx in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            va_z = va_z.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                enabled=scaler.is_enabled()):
                mu, lv = model(x)
                if args.survey_effect:
                    bs_ids = surveys_arr[bidx.numpy()]
                    groups = [torch.as_tensor(np.where(bs_ids == s)[0],
                                              device=device)
                              for s in np.unique(bs_ids)]
                    omega2 = torch.nn.functional.softplus(raw_omega) + 1e-6
                    loss = gls_survey_loss(mu.float(), y, va_z, lv.float(),
                                           omega2, groups)
                else:
                    loss = uq_loss(args.variant, mu, y, va_z, lv,
                                   beta=args.beta)
            scaler.scale(loss).backward()
            if args.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, args.clip)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            running += loss.item() * len(x)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()

        eval_model = ema.model if ema is not None else model
        vp = _predict(eval_model, va_dl, va_ds, device, ym, ys)
        vr2 = regression_metrics(vp["y_true"], vp["y_pred"])["r2_pearson"]
        omega2_orig = 0.0
        if args.survey_effect:
            omega2_orig = float(torch.nn.functional.softplus(
                raw_omega).detach()) * ys ** 2
        if args.variant == "homo":
            sel = vr2
            log.info("epoch %d loss=%.4f val_r2=%.4f (%.0fs)",
                     ep, running / len(tr_ds), vr2, time.time() - t0)
        else:
            vt = (vp["var_a"] if args.variant == "anchored"
                  else vp["var_e"] if args.variant == "learned"
                  else vp["var_a"] + vp["var_e"] + omega2_orig)
            vnll = gaussian_nll(vp["y_true"], vp["y_pred"], vt)
            sel = -vnll
            log.info("epoch %d loss=%.4f val_r2=%.4f val_nll=%.4f%s (%.0fs)",
                     ep, running / len(tr_ds), vr2, vnll,
                     f" omega2={omega2_orig:.4f}" if args.survey_effect else "",
                     time.time() - t0)

        if sel > best_sel:
            best_sel, patience = sel, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in eval_model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                log.info("early stop at epoch %d", ep)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    omega2_orig = 0.0
    if args.survey_effect:
        omega2_orig = float(torch.nn.functional.softplus(
            raw_omega).detach()) * ys ** 2
        log.info("estimated survey-effect variance omega^2 = %.4f "
                 "(label units); adds 2*omega^2=%.4f to the change floor",
                 omega2_orig, 2 * omega2_orig)
    ckpt = config.MODELS_DIR / f"{name}_{args.target}.pt"
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg),
                "variant": args.variant, "s2_route": args.s2_route,
                "omega2": omega2_orig,
                "norm": {"band_mean": bm, "band_std": bs,
                         "y_mean": ym, "y_std": ys}}, ckpt)
    log.info("saved %s", ckpt)
    if args.survey_effect:
        from .utils import save_json as _sj
        _sj({"model": name, "omega2": omega2_orig,
             "two_omega2_change_floor": 2 * omega2_orig,
             "var_dy_reference": 0.947},
            config.METRICS_DIR / f"{name}_omega2.json")

    parts = []
    # plain sequential loader for train predictions (the survey sampler
    # drops ragged tails and shuffles)
    tr_eval_dl = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True) \
        if args.survey_effect else tr_dl
    for dl, ds in [(tr_eval_dl, tr_ds), (va_dl, va_ds), (te_dl, te_ds)]:
        if dl is not None:
            parts.append(_predict(model, dl, ds, device, ym, ys,
                                  mc_dropout=args.mc_dropout))
    preds = pd.concat(parts, ignore_index=True)
    if args.survey_effect:
        preds["var_e"] = preds["var_e"] + omega2_orig

    homo_var = None
    if args.variant == "homo":
        v = preds[preds["split"] == "val"]
        homo_var = float(np.mean((v["y_true"] - v["y_pred"]) ** 2))
    preds = finalize_vars(preds, args.variant, homo_var)

    evaluate_predictions(
        preds[["DHSID_EA", "cname", "split", "y_true", "y_pred"]].copy(),
        name, args.target)
    evaluate_uq_predictions(preds, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="n-anchored heteroscedastic level model")
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--s2-route", default="prior",
                    choices=["prior", "fixed1", "dhs"])
    ap.add_argument("--epochs", type=int, default=config.CNN.epochs)
    ap.add_argument("--batch-size", type=int, default=config.CNN.batch_size)
    ap.add_argument("--backbone", default=config.CNN.backbone,
                    help="resnet18/50 or a timm ViT, e.g. vit_base_patch16_224 "
                         "(foundation-model baseline)")
    ap.add_argument("--fm-ckpt", default=None,
                    help="satellite-FM encoder checkpoint (e.g. SatMAE "
                         "fmow_pretrain.pth); omit for timm ImageNet weights")
    ap.add_argument("--workers", type=int, default=config.CNN.num_workers)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--beta", type=float, default=0.5,
                    help="beta-NLL weighting (0=plain NLL, 0.5=default, 1=~MSE)")
    ap.add_argument("--survey-effect", action="store_true", default=False,
                    help="GLS marginal ML with a per-survey random effect "
                         "(learnable omega^2); requires --variant both")
    ap.add_argument("--lr", type=float, default=None,
                    help="override learning rate (default from config: 1e-3)")
    ap.add_argument("--wd", type=float, default=None,
                    help="override weight decay (default 1e-4)")
    ap.add_argument("--init-from", default=None,
                    help="warm-start from a HeteroResNet checkpoint")
    ap.add_argument("--freeze-mean", action="store_true", default=False,
                    help="two-stage: freeze backbone+mu, train variance head only")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="EMA decay for eval weights (0=off; try 0.998)")
    ap.add_argument("--freeze-bn", action="store_true", default=False,
                    help="keep pretrained BatchNorm running stats (helps "
                         "held-out-country generalisation)")
    ap.add_argument("--warmup-frozen", type=int, default=0,
                    help="freeze the backbone for the first N epochs")
    ap.add_argument("--clip", type=float, default=1.0,
                    help="grad-norm clip (0=off)")
    ap.add_argument("--patience", type=int, default=config.CNN.early_stop_patience,
                    help="early-stop patience (epochs)")
    ap.add_argument("--mc-dropout", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--no-nightlights", dest="use_nightlights",
                    action="store_false", default=True)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
