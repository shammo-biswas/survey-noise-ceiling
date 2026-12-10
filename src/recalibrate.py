"""
Uniform post-hoc variance recalibration on the VALIDATION split (pre-specified
protocol; run once; test read once).

For every UQ model we fit, by minimizing val NLL:
  (i)  scalar:   var' = var_a + t * var_e          (anchored part NOT rescaled)
                 var' = t * var_tot                (models without an anchor)
  (ii) grouped:  separate t for urban / rural clusters.

This is standard temperature scaling (Guo et al. 2017) extended to
heteroscedastic regression, applied IDENTICALLY to every method. The
theory-backed hypothesis: anchoring makes recalibration transfer better under
country shift, because the design-fixed sigma_a^2 needs no correction, so only
the (smaller) epistemic part is rescaled.

Outputs: outputs/metrics/recalibration_table.csv + stdout summary.

    python -m src.recalibrate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import config
from .uq_metrics import coverage, ece_regression, gaussian_nll
from .utils import get_logger

log = get_logger()

MODELS = [
    ("uq_both_2stage", "SANE 2-stage", True),
    ("uq_both_b0_2stage", "SANE 2-stage (beta0 head)", True),
    ("uq_both_lr0.0002_wd0.01_ema_fbn_s1", "SANE both (s1)", True),
    ("uq_both_lr0.0002_wd0.01_ema_fbn_s2", "SANE both (s2)", True),
    ("uq_both_lr0.0002_wd0.01_ema_fbn_s3", "SANE both (s3)", True),
    ("uq_both_gls_lr0.0002_wd0.01_ema_fbn", "SANE+GLS", True),
    ("uq_both_fixed1_lr0.0002_wd0.01_ema_fbn", "fixed s2=1", True),
    ("uq_learned_lr0.0002_wd0.01_ema_fbn_s1", "learned (s1)", False),
    ("uq_learned_lr0.0002_wd0.01_ema_fbn_s2", "learned (s2)", False),
    ("uq_learned_lr0.0002_wd0.01_ema_fbn_s3", "learned (s3)", False),
    ("uq_homo_lr0.0002_wd0.01_ema_fbn", "homoscedastic", False),
    ("uq_both_fm-vit-in1k_lr5e-05_wd0.01_ema", "ViT FM", True),
    ("ensemble_uq_both_lr0.0002_wd0.01_ema_fbn", "deep ensemble", True),
    # DINOv3-SAT frozen-probe SANE (feature-space); appear once trained
    ("hybridsane_both_flag_2stage", "SANE-F hybrid (flagship)", True),
    ("featsane_both_dino+spec_2stage", "DINOv3-SAT+spec SANE (2stage)", True),
    ("featsane_both_dino+spec", "DINOv3-SAT+spec SANE", True),
    ("featsane_both_dino", "DINOv3-SAT SANE (RGB only)", True),
    ("featsane_learned_dino+spec", "DINOv3-SAT+spec learned-σ", False),
    ("featsane_both_dino_prithvi", "Prithvi-EO-2.0 probe (SANE)", True),
    ("featsane_both_dino+spec_prithvi", "Prithvi-EO-2.0+spec (SANE)", True),
    ("featsane_both_dino+spec_dinoft", "DINOv3 LoRA fine-tuned+spec (SANE)", True),
]


def _fit_t(y, mu, va, ve):
    """Scalar t minimizing val NLL of var_a + t*var_e (t in [0.05, 50])."""
    def nll(logt):
        return gaussian_nll(y, mu, va + np.exp(logt) * ve)
    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(50)),
                        method="bounded")
    return float(np.exp(r.x))


def _metrics(g, var):
    return {"nll": gaussian_nll(g.y_true, g.y_pred, var),
            "ece": ece_regression(g.y_true, g.y_pred, var),
            "cov90": coverage(g.y_true, g.y_pred, var)}


def _sub(g, var, mask):
    return gaussian_nll(g.y_true[mask], g.y_pred[mask], var[mask])


def recal(name, label, anchored):
    p = config.METRICS_DIR / f"{name}_preds.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    if "var_tot" not in d or d["var_tot"].isna().all():
        return None
    va_col = d["var_a"].fillna(0).values if "var_a" in d else np.zeros(len(d))
    if not anchored or va_col.max() == 0:
        va_col = np.zeros(len(d))
        ve_col = d["var_tot"].values
    else:
        ve_col = np.maximum(d["var_tot"].values - va_col, 1e-4)
    d = d.assign(_va=va_col, _ve=ve_col)
    va_, te_ = d[d.split == "val"], d[d.split == "test"]
    if len(va_) < 500 or len(te_) < 500:
        return None

    # raw
    raw = _metrics(te_, te_._va.values + te_._ve.values)
    # scalar t on val
    t = _fit_t(va_.y_true.values, va_.y_pred.values, va_._va.values,
               va_._ve.values)
    var_s = te_._va.values + t * te_._ve.values
    scal = _metrics(te_, var_s)
    # grouped t (urban/rural) on val
    var_g = np.array(te_._va.values + te_._ve.values)  # fallback
    ts = {}
    if "urban" in d.columns:
        u_va = va_["urban"].astype(str).str.upper().str[0].values
        u_te = te_["urban"].astype(str).str.upper().str[0].values
        var_g = np.empty(len(te_))
        for grp in ("U", "R"):
            mv, mt = u_va == grp, u_te == grp
            tg = _fit_t(va_.y_true.values[mv], va_.y_pred.values[mv],
                        va_._va.values[mv], va_._ve.values[mv])
            ts[grp] = round(tg, 2)
            var_g[mt] = te_._va.values[mt] + tg * te_._ve.values[mt]
    grp = _metrics(te_, var_g)

    # subgroups after scalar recal
    p20 = te_.y_true <= te_.y_true.quantile(0.2)
    subs = {"p20_nll": _sub(te_, var_s, p20.values)}
    if "n_hh" in te_.columns:
        sn = te_.n_hh <= te_.n_hh.quantile(0.25)
        subs["smalln_nll"] = _sub(te_, var_s, sn.values)

    row = {"model": label, "anchored": anchored, "t": round(t, 2),
           "t_urban": ts.get("U"), "t_rural": ts.get("R"),
           "raw_nll": round(raw["nll"], 4), "recal_nll": round(scal["nll"], 4),
           "grp_nll": round(grp["nll"], 4),
           "raw_ece": round(raw["ece"], 4), "recal_ece": round(scal["ece"], 4),
           "grp_ece": round(grp["ece"], 4),
           "recal_cov90": round(scal["cov90"], 4),
           "recal_p20_nll": round(subs["p20_nll"], 4),
           "recal_smalln_nll": round(subs.get("smalln_nll", np.nan), 4)}
    return row


def main():
    rows = [r for m in MODELS if (r := recal(*m)) is not None]
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "recalibration_table.csv", index=False)
    log.info("VAL-FITTED RECALIBRATION (uniform protocol, test read once)\n%s",
             tab.to_string(index=False))


if __name__ == "__main__":
    main()
