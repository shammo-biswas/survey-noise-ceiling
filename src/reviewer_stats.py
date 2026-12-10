"""Supplementary statistics: clustered bootstrap CIs, ICC-adjusted power,
and estimator sensitivity to the within-stratum tuning constants.

    python -m src.reviewer_stats
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config
from .noise_model import attach_n, fit_s2_within_strata
from .utils import get_logger, load_json, save_json

log = get_logger()
MET = config.METRICS_DIR
B = 3000


def _r2(y, p):
    return float(np.corrcoef(y, p)[0, 1] ** 2)


def _load(tag, idx):
    d = pd.read_parquet(MET / f"{tag}_preds.parquet")
    d = d[d.split == "test"]
    if "cname" not in d.columns:
        d = d.merge(idx, on="DHSID_EA", how="left")
    return d


def _boot_units(groups, units, stat, rng):
    out = []
    for _ in range(B):
        take = rng.choice(units, len(units), replace=True)
        v = stat(np.concatenate([groups[u] for u in take]))
        if v is not None:
            out.append(v)
    return np.asarray(out)


def clustered_ci() -> dict:
    """Country-clustered bootstrap; the generalization unit is the country."""
    rng = np.random.default_rng(0)
    idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "cname"]]
    out = {"_note": "country-clustered nonparametric bootstrap, "
                    f"B={B}; the resampling unit is the test country",
           "level_marginal": {}, "level_paired_vs_sanef": {},
           "district_change": {}, "fusion_revisit": {}}

    models = [("hybridsane_both_flag_2stage", "SANE-F"),
              ("featsane_both_dino+spec_flag_2stage", "DINOv3+spec concat"),
              ("featsane_both_dino", "DINOv3-SAT RGB probe"),
              ("baseline_rf", "Random forest"),
              ("uq_both_2stage", "ResNet SANE"),
              ("uq_homo_lr0.0002_wd0.01_ema_fbn", "ResNet homoscedastic")]

    loaded = {}
    for tag, lab in models:
        try:
            loaded[lab] = _load(tag, idx)
        except FileNotFoundError:
            log.warning("missing preds: %s", tag)

    for lab, d in loaded.items():
        g = {k: np.asarray(v) for k, v in d.groupby("cname").indices.items()}
        yt, yp = d.y_true.to_numpy(), d.y_pred.to_numpy()
        b = _boot_units(g, np.array(list(g)),
                        lambda ii: _r2(yt[ii], yp[ii]) if yt[ii].std() > 0 else None,
                        rng)
        out["level_marginal"][lab] = {
            "r2": round(_r2(yt, yp), 4), "n": int(len(d)),
            "n_countries": int(d.cname.nunique()),
            "ci95": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]}

    base = loaded["SANE-F"][["DHSID_EA", "cname", "y_true", "y_pred"]]
    for lab, d in loaded.items():
        if lab == "SANE-F":
            continue
        m = base.merge(d[["DHSID_EA", "y_pred"]], on="DHSID_EA",
                       suffixes=("", "_o"))
        g = {k: np.asarray(v) for k, v in m.groupby("cname").indices.items()}
        yt, pa, pb = m.y_true.to_numpy(), m.y_pred.to_numpy(), m.y_pred_o.to_numpy()
        b = _boot_units(g, np.array(list(g)),
                        lambda ii: _r2(yt[ii], pa[ii]) - _r2(yt[ii], pb[ii]), rng)
        out["level_paired_vs_sanef"][lab] = {
            "delta_r2": round(_r2(yt, pa) - _r2(yt, pb), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])],
            "p_gt_0": round(float(np.mean(b > 0)), 3)}

    for tag, lab in [("delta_admin_resnet_difflevels", "ResNet difflevels"),
                     ("delta_admin_sanef_difflevels", "SANE-F difflevels")]:
        d = pd.read_parquet(MET / f"{tag}_preds.parquet")
        d = d[d.split == "test"]
        g = {k: np.asarray(v) for k, v in d.groupby("cname").indices.items()}
        yt, yp = d.y_true.to_numpy(), d.y_pred.to_numpy()
        b = _boot_units(g, np.array(list(g)),
                        lambda ii: _r2(yt[ii], yp[ii]) if yt[ii].std() > 0 else None,
                        rng)
        out["district_change"][lab] = {
            "r2": round(_r2(yt, yp), 4), "n": int(len(d)),
            "ci95": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]}

    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    for tag, lab in [("fusion_hybridsane_both_flag_2stage_level", "SANE-F source"),
                     ("fusion_uq_both_2stage_level", "ResNet SANE source")]:
        fu = pd.read_parquet(MET / f"{tag}.parquet")[["DHSID_EA", "y_fused"]]
        d = pairs.merge(fu, left_on="DHSID_EA1", right_on="DHSID_EA").reset_index(drop=True)
        raw = ((d.y1 - d.y2) ** 2).to_numpy()
        fus = ((d.y_fused - d.y2) ** 2).to_numpy()
        g = {k: np.asarray(v) for k, v in d.groupby("cname").indices.items()}
        b = _boot_units(g, np.array(list(g)),
                        lambda ii: 100 * (1 - fus[ii].mean() / raw[ii].mean()), rng)
        out["fusion_revisit"][lab] = {
            "gain_pct": round(100 * (1 - fus.mean() / raw.mean()), 2),
            "n_pairs": int(len(d)), "n_countries": int(d.cname.nunique()),
            "ci95": [round(float(x), 2) for x in np.percentile(b, [2.5, 97.5])],
            "p_gt_0": round(float(np.mean(b > 0)), 3)}
    return out


def icc_power() -> dict:
    """k_min when pooled errors are correlated: Var = sigma^2/k [1+(k-1)rho]."""
    s2 = load_json(config.OUTPUT_DIR / "s2_estimates.json")["s2_global"]
    disp = float(pd.read_csv(MET / "robust_jitter.csv").sigma_disp2_bound.mean())
    df = attach_n(pd.read_csv(config.LABELS_CSV), config.TARGET)
    nbar = float(df["n_hh"].median())
    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    sd = float((pairs.y2 - pairs.y1).std())
    z = norm.ppf(0.975) + norm.ppf(0.80)
    noise = 2 * config.DEFF * s2 / nbar + 2 * disp

    d = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet")
    d = d[d.split == "test"].copy()
    if "adm1dhs" not in d.columns:
        idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "adm1dhs"]]
        d = d.merge(idx, left_on="DHSID_EA1", right_on="DHSID_EA", how="left")
    d["res"] = d.y_true - d.y_pred
    key = ["cname", "adm1dhs", "year"]
    sz = d.groupby(key)["res"].size()
    sub = d.set_index(key).loc[sz[sz >= 3].index]
    grp = sub.groupby(level=[0, 1, 2])["res"]
    k0 = float(grp.size().mean())
    msb = float((((grp.mean() - sub.res.mean()) ** 2) * grp.size()).sum()
                / (grp.ngroups - 1))
    msw = float(grp.apply(lambda x: ((x - x.mean()) ** 2).sum()).sum()
                / (len(sub) - grp.ngroups))
    icc = max((msb - msw) / (msb + (k0 - 1) * msw), 0.0)

    rows = []
    for rho in (0.0, 0.005, 0.01, 0.02, 0.05, 0.10, round(icc, 4)):
        rec = {"rho": rho,
               "detectable_floor_SD": round(z * np.sqrt(noise * rho) / sd, 3)}
        for frac in (0.2, 0.5):
            D = (frac * sd) ** 2
            den = D - z ** 2 * noise * rho
            rec[f"k_min_{frac}SD"] = (None if den <= 0
                                      else int(np.ceil(z ** 2 * noise * (1 - rho) / den)))
        rows.append(rec)
    return {"_note": "k_min(rho) = z^2 U (1-rho) / (Delta^2 - z^2 U rho); "
                     "null k_min means no aggregation suffices",
            "noise_unit": round(noise, 4), "sd_change": round(sd, 4),
            "z": round(z, 4), "nbar": nbar,
            "residual_icc_district_year": round(icc, 4),
            "residual_icc_note": "UPPER bound on the measurement-error ICC: the "
                                 "residual also carries genuine district-correlated "
                                 "change, which is signal, not noise",
            "n_district_years": int(grp.ngroups), "mean_clusters": round(k0, 1),
            "sweep": rows}


def s2_sensitivity() -> dict:
    """Robustness of s-hat^2 to the estimator's three tuning constants."""
    df = pd.read_csv(config.LABELS_CSV)
    base = fit_s2_within_strata(df, config.TARGET, quiet=True)
    out = {"base": {"s2": round(base["s2"], 4), "t": round(base["t"], 2),
                    "n_strata": base["n_strata"],
                    "groups": {k: round(v, 3) for k, v in base["groups"].items()}},
           "min_stratum": [], "shrinkage_k": []}
    for m in (5, 8, 12, 20, 30):
        f = fit_s2_within_strata(df, config.TARGET, min_stratum=m, quiet=True)
        out["min_stratum"].append(
            {"min_stratum": m, "s2": round(f["s2"], 4), "t": round(f["t"], 2),
             "n_strata": f["n_strata"], "n_clusters": f["n_clusters"],
             "groups": {k: round(v, 3) for k, v in f["groups"].items()}})
    for k in (0.0, 10.0, 30.0, 100.0, 300.0):
        f = fit_s2_within_strata(df, config.TARGET, k=k, quiet=True)
        out["shrinkage_k"].append(
            {"k": k, "s2": round(f["s2"], 4),
             "groups": {kk: round(v, 3) for kk, v in f["groups"].items()}})
    return out


def main() -> None:
    res = {"clustered_ci": clustered_ci(),
           "icc_power": icc_power(),
           "s2_sensitivity": s2_sensitivity()}
    save_json(res, MET / "reviewer_stats.json")
    log.info("wrote %s", MET / "reviewer_stats.json")


if __name__ == "__main__":
    main()
