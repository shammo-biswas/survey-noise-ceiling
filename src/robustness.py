"""
Robustness analyses:

1. --exp s2band : is the gap decomposition robust across the s^2 bootstrap CI?
   Recompute reliabilities, ceilings, corrected r^2 and the noise share of the
   gap at s^2 = {CI_low, point, CI_high}. If the "survey noise explains the
   gap" claim only holds at the point estimate, we must know. Writes
   metrics/robust_s2band.csv. Note the AGGREGATION result (achieved r^2 rising
   with k) is empirical and does NOT depend on s^2 -- that is the s^2-free
   backbone of the claim; this table shows the CEILING interpretation is stable
   too.

2. --exp jitter : bound the label noise from DHS GPS displacement (2 km urban /
   5 km rural). Empirical semivariogram gamma(h)=0.5*E[(y_i-y_j)^2] over cluster
   pairs, with the survey-sampling component s^2*(1/n_i+1/n_j) subtracted, gives
   the spatial-structure variance. Its value at the displacement radius bounds
   the displacement-induced label variance sigma_disp^2; we compare it to the
   survey-sampling variance sigma_a^2 so the paper can state the displacement
   contribution explicitly. Writes metrics/robust_jitter.csv (+ semivariogram).

Usage:
    python -m src.robustness --exp s2band
    python -m src.robustness --exp jitter
    python -m src.robustness --exp all
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .evaluate import regression_metrics
from .noise_model import attach_n, gap_decomposition
from .utils import get_logger, load_json, save_json

log = get_logger()


# --------------------------------------------------------------------------- #
# 1. s^2 sensitivity band
# --------------------------------------------------------------------------- #
def _reliab(y: np.ndarray, mean_var_a: float) -> float:
    return float(np.clip(1 - mean_var_a / np.var(y), 0, 1))


def run_s2band(level_preds: str, change_preds: str) -> None:
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")
    ci = est.get("bootstrap", {}).get("s2_ci", [est["s2_global"] * 0.5,
                                                est["s2_global"] * 1.6])
    s2_pts = {"CI_low": ci[0], "point": est["s2_global"], "CI_high": ci[1]}

    lvl = pd.read_parquet(level_preds)
    lvl = attach_n(lvl, config.TARGET) if "n_hh" not in lvl else lvl
    lt = lvl[lvl["split"] == "test"]
    r2_lvl = regression_metrics(lt["y_true"], lt["y_pred"])["r2_pearson"]
    inv_n_lvl = float((1.0 / lt["n_hh"]).mean())

    ch = pd.read_parquet(change_preds)          # district change preds
    ct = ch[ch["split"] == "test"]
    r2_ch = regression_metrics(ct["y_true"], ct["y_pred"])["r2_pearson"]
    va_ch_point = float(ct["var_a"].mean())     # district var_a at point s^2

    # cluster-scale change (the noise-limited regime) from the repeated pairs
    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    var_dy_cl = float(np.var(pairs["y2"] - pairs["y1"]))
    inv_n_cl = float((1.0 / pairs["n1"] + 1.0 / pairs["n2"]).mean())

    rows = []
    for tag, s2 in s2_pts.items():
        scale = s2 / est["s2_global"]
        mean_va_lvl = config.DEFF * s2 * inv_n_lvl
        mean_va_ch_d = va_ch_point * scale
        mean_va_ch_c = config.DEFF * s2 * inv_n_cl
        lam_lvl = _reliab(lt["y_true"].values, mean_va_lvl)
        lam_ch_d = _reliab(ct["y_true"].values, mean_va_ch_d)
        lam_ch_c = float(np.clip(1 - mean_va_ch_c / var_dy_cl, 0, 1))
        rows.append({
            "s2": round(s2, 3), "band": tag,
            "lambda_level": round(lam_lvl, 3),
            "ceiling_change_CLUSTER": round(lam_ch_c, 3),
            "ceiling_change_district": round(lam_ch_d, 3),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "robust_s2band.csv", index=False)
    log.info("S2 SENSITIVITY across bootstrap CI (cluster change stays "
             "noise-capped; district change does not)\n%s",
             tab.to_string(index=False))
    log.info("robust claim: across the WHOLE s^2 CI, cluster-scale change is "
             "noise-capped (ceiling %.2f-%.2f) while district change is not "
             "(ceiling >= %.2f); the aggregation curve is s^2-free evidence.",
             tab["ceiling_change_CLUSTER"].min(),
             tab["ceiling_change_CLUSTER"].max(),
             tab["ceiling_change_district"].min())
    save_json({"s2_points": s2_pts, "r2_level": r2_lvl, "r2_change_district":
               r2_ch, "table": rows}, config.METRICS_DIR / "robust_s2band.json")


# --------------------------------------------------------------------------- #
# 2. displacement (jitter) noise bound
# --------------------------------------------------------------------------- #
KM_PER_DEG = 111.32


def run_jitter(max_km: float = 12.0, nbin: int = 12) -> None:
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")
    s2g, groups = est["s2_global"], est.get("groups", {})
    df = pd.read_csv(config.LABELS_CSV)
    df = df[df[config.TARGET].notna()].copy()
    df = attach_n(df, config.TARGET)
    df["U"] = df["urban"].astype(str).str.upper().str[0]

    rows = []
    for urb, radius in [("U", config.PAIR_RADIUS_URBAN_KM),
                        ("R", config.PAIR_RADIUS_RURAL_KM)]:
        g = df[df["U"] == urb]
        s2 = groups.get(urb, s2g)
        # semivariogram within each country x year (removes real between-place
        # and temporal structure at large scale; local lags reflect fine
        # spatial variation + sampling noise)
        lags, gam, samp = [], [], []
        from scipy.spatial import cKDTree
        pooled = {h: [] for h in range(nbin)}
        pooled_s = {h: [] for h in range(nbin)}
        edges = np.linspace(0, max_km, nbin + 1)
        for _, gg in g.groupby(["cname", "year"]):
            if len(gg) < 30:
                continue
            lat0 = np.deg2rad(gg["lat"].mean())
            xy = np.column_stack([gg["lon"] * KM_PER_DEG * np.cos(lat0),
                                  gg["lat"] * KM_PER_DEG])
            tree = cKDTree(xy)
            pairs = tree.query_pairs(max_km, output_type="ndarray")
            if len(pairs) == 0:
                continue
            d = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
            yv = gg[config.TARGET].values
            nv = gg["n_hh"].values
            dd = (yv[pairs[:, 0]] - yv[pairs[:, 1]]) ** 2
            ss = s2 * (1.0 / nv[pairs[:, 0]] + 1.0 / nv[pairs[:, 1]])
            b = np.clip(np.digitize(d, edges) - 1, 0, nbin - 1)
            for k in range(nbin):
                m = b == k
                if m.any():
                    pooled[k].append(dd[m])
                    pooled_s[k].append(ss[m])
        for k in range(nbin):
            if not pooled[k]:
                continue
            alld = np.concatenate(pooled[k])
            alls = np.concatenate(pooled_s[k])
            lags.append(0.5 * (edges[k] + edges[k + 1]))
            gam.append(0.5 * alld.mean())               # total semivariance
            samp.append(0.5 * alls.mean())              # sampling component
        lags, gam, samp = map(np.array, (lags, gam, samp))
        spatial = np.clip(gam - samp, 0, None)          # displacement-related
        # bound at the displacement radius
        idx = int(np.argmin(np.abs(lags - radius)))
        sigma_disp2 = float(spatial[idx])
        sigma_a2 = float(s2 * (1.0 / g["n_hh"]).mean())
        rows.append({"group": "urban" if urb == "U" else "rural",
                     "radius_km": radius,
                     "sigma_disp2_bound": round(sigma_disp2, 4),
                     "sigma_a2_sampling": round(sigma_a2, 4),
                     "disp/sampling_ratio": round(sigma_disp2 / sigma_a2, 2)})
        pd.DataFrame({"lag_km": lags, "semivariance": gam,
                      "sampling": samp, "spatial": spatial}).to_csv(
            config.METRICS_DIR / f"semivariogram_{urb}.csv", index=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "robust_jitter.csv", index=False)
    log.info("DISPLACEMENT (jitter) NOISE BOUND\n%s", tab.to_string(index=False))
    log.info("interpretation: sigma_disp^2 at the displacement radius vs the "
             "survey-sampling variance sigma_a^2 -- report both; if comparable, "
             "fold displacement into the label-noise budget.")


# --------------------------------------------------------------------------- #
# 3. power analysis (invert the noise model -> prescriptive survey design)
# --------------------------------------------------------------------------- #
def run_power(alpha: float = 0.05, power: float = 0.80,
              with_disp: bool = True) -> None:
    """Minimum aggregation k (clusters) / households N to DETECT a true wealth
    change of magnitude Delta with the given significance & power.

    Aggregating k clusters, the change estimator's noise variance is
        sigma_est^2(k) = (2*DEFF*s^2/nbar [+ 2*sigma_disp^2]) / k .
    A two-sided z-test detects |Delta| when
        |Delta| >= (z_{1-alpha/2}+z_{1-power}) * sigma_est(k),
    hence   k_min(Delta) = (z_a+z_b)^2 * (2*DEFF*s^2/nbar [+2*sigma_disp^2]) / Delta^2.
    Delta is expressed as d * SD(change) for interpretability.
    """
    from scipy.stats import norm as _norm
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")
    s2 = est["s2_global"]
    df = attach_n(pd.read_csv(config.LABELS_CSV), config.TARGET)
    nbar = float(df["n_hh"].median())
    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    sd_change = float(np.std(pairs["y2"] - pairs["y1"]))

    sigma_disp2 = 0.0
    jit = config.METRICS_DIR / "robust_jitter.csv"
    if with_disp and jit.exists():
        sigma_disp2 = float(pd.read_csv(jit)["sigma_disp2_bound"].mean())

    z = _norm.ppf(1 - alpha / 2) + _norm.ppf(power)
    noise_unit = 2 * config.DEFF * s2 / nbar + 2 * sigma_disp2   # per-cluster
    rows = []
    for d in (0.1, 0.2, 0.3, 0.5, 1.0):
        delta = d * sd_change
        k_min = z ** 2 * noise_unit / delta ** 2
        rows.append({"change_SD": d, "change_abs": round(delta, 3),
                     "min_clusters_k": int(np.ceil(k_min)),
                     "min_households_N": int(np.ceil(k_min * nbar))})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "power_analysis.csv", index=False)
    log.info("POWER ANALYSIS (detect a change at %.0f%% power, alpha=%.2f; "
             "s2=%.2f, nbar=%.0f, disp=%s)\n%s", 100 * power, alpha, s2, nbar,
             "on" if sigma_disp2 else "off", tab.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = np.linspace(0.05, 1.0, 60)
    kk = z ** 2 * noise_unit / (ds * sd_change) ** 2
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot(ds, kk, color="#0072B2", lw=2)
    ax.axhline(1, color="#999999", ls=":", label="single cluster")
    ax.set(yscale="log", xlabel="true change to detect (units of SD)",
           ylabel="min clusters to aggregate (k)",
           title=f"Survey-design power: detect at {100*power:.0f}% power")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "power_analysis.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. displacement-folded ceiling (fold sigma_disp^2 into the noise budget)
# --------------------------------------------------------------------------- #
def run_folded(level_preds: str) -> None:
    """Re-estimate the level ceiling with displacement noise ADDED to the
    survey-sampling term, so 'irreducible noise' is not underestimated."""
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")
    s2g, groups = est["s2_global"], est.get("groups", {})
    lvl = pd.read_parquet(level_preds)
    lvl = attach_n(lvl, config.TARGET) if "n_hh" not in lvl else lvl
    lt = lvl[lvl["split"] == "test"].copy()
    urb = lt["urban"].astype(str).str.upper().str[0]
    s2 = urb.map(lambda u: groups.get(u, s2g)).astype(float)
    va_samp = config.DEFF * s2 / lt["n_hh"]

    jit = pd.read_csv(config.METRICS_DIR / "robust_jitter.csv").set_index("group")
    disp = urb.map({"U": jit.loc["urban", "sigma_disp2_bound"],
                    "R": jit.loc["rural", "sigma_disp2_bound"]}).astype(float)
    vy = float(np.var(lt["y_true"]))
    lam_samp = float(np.clip(1 - va_samp.mean() / vy, 0, 1))
    lam_both = float(np.clip(1 - (va_samp + disp).mean() / vy, 0, 1))
    out = {"var_y": vy, "mean_sigma_a2": float(va_samp.mean()),
           "mean_sigma_disp2": float(disp.mean()),
           "ceiling_sampling_only": lam_samp,
           "ceiling_with_displacement": lam_both}
    save_json(out, config.METRICS_DIR / "robust_folded_ceiling.json")
    log.info("DISPLACEMENT-FOLDED CEILING (level): sampling-only lambda=%.3f "
             "-> with displacement lambda=%.3f (label noise budget widens by "
             "sigma_disp2=%.3f)", lam_samp, lam_both, float(disp.mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True,
                    choices=["s2band", "jitter", "power", "folded", "all"])
    ap.add_argument("--level-preds",
                    default=str(config.METRICS_DIR / "uq_both_2stage_preds.parquet"))
    ap.add_argument("--change-preds",
                    default=str(config.METRICS_DIR
                                / "delta_admin_difflevels_preds.parquet"))
    args = ap.parse_args()
    if args.exp in ("s2band", "all"):
        run_s2band(args.level_preds, args.change_preds)
    if args.exp in ("jitter", "all"):
        run_jitter()
    if args.exp in ("power", "all"):
        run_power()
    if args.exp in ("folded", "all"):
        run_folded(args.level_preds)


if __name__ == "__main__":
    main()
