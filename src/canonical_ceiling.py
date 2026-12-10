"""
CANONICAL ceilings & gap decomposition -- the single authoritative source the
paper cites. Every
reliability is computed on the SAME test split as the r^2 it bounds, using that
prediction set's OWN per-cluster survey variance var_a (which already carries
the urban/rural s^2 groups and DEFF). Nothing here recomputes mean(1/n) on a
different population.

For each task t with test predictions (y, ŷ, var_a):
    r2_t   = squared Pearson corr on the test split
    lam_t  = 1 - mean(var_a) / Var(y)          (reliability = r^2 ceiling)
    r2c_t  = r2_t / lam_t                       (attenuation-corrected)
Gap decomposition (level vs cluster-change), exact identity:
    gap = r2c_lvl*(lam_lvl - lam_dy)  +  (r2c_lvl - r2c_dy)*lam_dy
          [ noise-irreducible ]          [ model-addressable ]

Also reports: (a) the honest headline = noise share of the gap (~30%);
(b) the displacement-folded version (var_a += sigma_disp^2), which roughly
doubles the label-noise budget and raises the noise share; (c) the s^2
bootstrap-CI band, computed by scaling the SAME per-cluster var_a by s2/ŝ2.

Writes outputs/metrics/ceilings_canonical.json  (authoritative).

Usage:
    python -m src.canonical_ceiling
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .evaluate import regression_metrics
from .noise_model import gap_decomposition
from .utils import get_logger, load_json, save_json

log = get_logger()


def _disp_map():
    p = config.METRICS_DIR / "robust_jitter.csv"
    if not p.exists():
        return None
    j = pd.read_csv(p).set_index("group")["sigma_disp2_bound"]
    return {"U": float(j.get("urban", 0)), "R": float(j.get("rural", 0))}


def _ceiling(preds_path: str, with_disp=False, disp_mult: int = 1) -> dict:
    """disp_mult=2 for CHANGE labels: each survey round's location is displaced
    independently, so displacement noise enters a difference twice (consistent
    with the power analysis, which uses 2*sigma_disp^2)."""
    d = pd.read_parquet(preds_path)
    t = d[d["split"] == "test"].copy()
    if "var_a" not in t or float(t["var_a"].mean()) == 0:
        raise SystemExit(f"{preds_path}: needs nonzero per-cluster var_a "
                         "(use an anchored/both/2stage or delta preds file)")
    va = t["var_a"].astype(float).values
    if with_disp and "urban" in t:
        dm = _disp_map()
        if dm:
            va = va + disp_mult * t["urban"].astype(str).str.upper().str[0] \
                .map(dm).values
    vy = float(np.var(t["y_true"]))
    r2 = regression_metrics(t["y_true"], t["y_pred"])["r2_pearson"]
    lam = float(np.clip(1 - np.mean(va) / vy, 1e-6, 1.0))
    return {"n": int(len(t)), "r2": r2, "mean_var_a": float(np.mean(va)),
            "var_y": vy, "lambda": lam, "ceiling": lam,
            "r2_corrected": r2 / lam}


def _band(level_va, level_y, dy_va, dy_y, s2_ratio) -> tuple[float, float]:
    lam_l = float(np.clip(1 - np.mean(level_va) * s2_ratio / np.var(level_y),
                          0, 1))
    lam_d = float(np.clip(1 - np.mean(dy_va) * s2_ratio / np.var(dy_y), 0, 1))
    return lam_l, lam_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level",
                    default=str(config.METRICS_DIR / "uq_both_2stage_preds.parquet"))
    ap.add_argument("--cluster-change",
                    default=str(config.METRICS_DIR / "delta_both_nn_time_preds.parquet"))
    ap.add_argument("--district-change",
                    default=str(config.METRICS_DIR / "delta_admin_difflevels_preds.parquet"))
    args = ap.parse_args()

    lvl = _ceiling(args.level)
    dyc = _ceiling(args.cluster_change)
    dyd = _ceiling(args.district_change)
    lvl_d = _ceiling(args.level, with_disp=True)
    dyc_d = _ceiling(args.cluster_change, with_disp=True, disp_mult=2)

    # main decomposition: spatial level vs cluster-scale change
    dec = gap_decomposition(lvl["r2"], lvl["lambda"], dyc["r2"], dyc["lambda"])
    dec_disp = gap_decomposition(lvl_d["r2"], lvl_d["lambda"],
                                 dyc_d["r2"], dyc_d["lambda"])

    # s^2 CI band (scale the SAME per-cluster var_a)
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")
    s2g = est["s2_global"]
    ci = est.get("bootstrap", {}).get("s2_ci", [s2g, s2g])
    lt = pd.read_parquet(args.level)
    lt = lt[lt.split == "test"]
    ct = pd.read_parquet(args.cluster_change)
    ct = ct[ct.split == "test"]
    dt = pd.read_parquet(args.district_change)
    dt = dt[dt.split == "test"]
    band = []
    for tag, s2 in [("CI_low", ci[0]), ("point", s2g), ("CI_high", ci[1])]:
        rr = s2 / s2g
        lam_l = float(np.clip(1 - lt["var_a"].mean() * rr / np.var(lt.y_true), 0, 1))
        lam_c = float(np.clip(1 - ct["var_a"].mean() * rr / np.var(ct.y_true), 0, 1))
        lam_d = float(np.clip(1 - dt["var_a"].mean() * rr / np.var(dt.y_true), 0, 1))
        band.append({"band": tag, "s2": round(s2, 3),
                     "lambda_level": round(lam_l, 3),
                     "ceiling_change_cluster": round(lam_c, 3),
                     "ceiling_change_district": round(lam_d, 3)})

    out = {
        "_note": "AUTHORITATIVE ceilings; supersedes noise_floor.json / "
                 "gap_decomposition*.json / robust_s2band.csv for the paper.",
        "level": lvl, "change_cluster": dyc, "change_district": dyd,
        "gap_decomposition": dec,
        "headline_noise_share_pct": round(100 * dec["noise_share_of_gap"], 1),
        "gap_decomposition_with_displacement": dec_disp,
        "headline_noise_share_pct_with_disp":
            round(100 * dec_disp["noise_share_of_gap"], 1),
        "s2_band": band,
        "sources": {"level": args.level, "cluster_change": args.cluster_change,
                    "district_change": args.district_change},
    }
    save_json(out, config.METRICS_DIR / "ceilings_canonical.json")
    log.info("CANONICAL CEILINGS (single source):")
    log.info("  level          r2=%.3f  lambda=%.3f  corrected=%.3f (n=%d)",
             lvl["r2"], lvl["lambda"], lvl["r2_corrected"], lvl["n"])
    log.info("  change-cluster r2=%.3f  lambda=%.3f  corrected=%.3f (n=%d)",
             dyc["r2"], dyc["lambda"], dyc["r2_corrected"], dyc["n"])
    log.info("  change-district r2=%.3f lambda=%.3f  corrected=%.3f (n=%d)",
             dyd["r2"], dyd["lambda"], dyd["r2_corrected"], dyd["n"])
    log.info("  HEADLINE: sampling noise explains %.1f%% of the level->change "
             "gap (%.1f%% with displacement folded in)",
             out["headline_noise_share_pct"],
             out["headline_noise_share_pct_with_disp"])
    log.info("  wrote %s", config.METRICS_DIR / "ceilings_canonical.json")


if __name__ == "__main__":
    main()
