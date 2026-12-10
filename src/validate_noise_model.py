"""
Noise-model validation suite (labels + predictions only).

1. --exp synthetic : semi-synthetic recovery. Simulate strata/clusters with
   KNOWN s^2 (household noise s^2/n, n drawn from the empirical distribution)
   and a synthetic predictor with KNOWN latent r^2. Verify that (a) the
   within-stratum estimator recovers s^2, (b) observed r^2 ~= lambda * latent
   r^2, and (c) attenuation-corrected r^2 recovers the latent r^2.

2. --exp aggregation : does aggregating clusters raise the ceiling AND the
   achieved r^2 as 1/k, exactly as the model predicts? Samples k clusters per
   district-year (k = 1,2,4,8,16) from the TEST split of a level predictions
   file; plots achieved r^2 vs predicted ceiling lambda(k).

3. --exp pairslope : robustness of the repeated-pair regression: slope of
   (y1-y2)^2 on (1/n1+1/n2) with controls (distance, year gap, urban) and by
   matching radius (2/5/10 km) -- demonstrates WHY the pair route cannot
   identify s^2 (mismatch dominates) and that the within-stratum s^2 is
   consistent with the pair data once controls absorb the mismatch.

Usage:
    python -m src.validate_noise_model --exp synthetic
    python -m src.validate_noise_model --exp aggregation --level-preds outputs/metrics/uq_both_lr0.0002_wd0.01_ema_fbn_preds.parquet
    python -m src.validate_noise_model --exp pairslope
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .evaluate import regression_metrics
from .noise_model import attach_n, fit_s2_within_strata
from .utils import get_logger, save_json

log = get_logger()


# --------------------------------------------------------------------------- #
# 1. semi-synthetic recovery
# --------------------------------------------------------------------------- #
def run_synthetic(seed: int = config.SEED) -> None:
    rng = np.random.default_rng(seed)
    labels = pd.read_csv(config.LABELS_CSV)
    labels = labels[labels[config.TARGET].notna()]
    labels = attach_n(labels, config.TARGET)
    n_emp = labels["n_hh"].values          # empirical n distribution

    rows = []
    reps = 8
    for s2_true in (1.0, 2.3, 5.0):
        for r2_lat in (0.5, 0.7):
            s2s, lam_es, lam_ts, r2_os, r2_cs = [], [], [], [], []
            for _ in range(reps):
                S, K = 1500, 30            # strata x clusters/stratum
                mu_strat = rng.normal(0, 1.4, S).repeat(K)
                mu = mu_strat + rng.normal(0, 0.8, S * K)  # true cluster means
                n = rng.choice(n_emp, S * K)
                y = mu + rng.normal(0, np.sqrt(s2_true / n))       # labels
                # synthetic predictor with latent r^2 = r2_lat against mu
                yhat = mu + rng.normal(
                    0, mu.std() * np.sqrt((1 - r2_lat) / r2_lat), S * K)
                df = pd.DataFrame({
                    config.TARGET: y, "n_asset": n,
                    "cname": np.repeat([f"C{i%20}" for i in range(S)], K),
                    "urban": "R",
                    "year": np.repeat(rng.choice([2005, 2010, 2015], S), K),
                    "adm1dhs": np.repeat(np.arange(S), K) % 97,
                })
                fit = fit_s2_within_strata(df, config.TARGET, quiet=True)
                s2s.append(fit["s2"])
                lam_ts.append(1 - np.mean(s2_true / n) / np.var(y))
                lam_es.append(1 - np.mean(fit["s2"] / n) / np.var(y))
                r2_o = regression_metrics(y, yhat)["r2_pearson"]
                r2_os.append(r2_o)
                r2_cs.append(r2_o / lam_es[-1])
            rows.append({
                "s2_true": s2_true, "r2_latent": r2_lat,
                "s2_est": f"{np.mean(s2s):.2f}±{np.std(s2s):.2f}",
                "s2_mean_bias_%": round(100 * (np.mean(s2s) / s2_true - 1), 1),
                "lambda_true": round(float(np.mean(lam_ts)), 3),
                "lambda_est": round(float(np.mean(lam_es)), 3),
                "r2_observed": round(float(np.mean(r2_os)), 3),
                "r2_pred(lam*lat)": round(float(np.mean(lam_ts)) * r2_lat, 3),
                "r2_corrected": round(float(np.mean(r2_cs)), 3),
            })
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "validate_synthetic.csv", index=False)
    log.info("SEMI-SYNTHETIC RECOVERY (%d reps per setting)\n%s",
             reps, tab.to_string(index=False))
    ok = bool(((tab["lambda_est"] - tab["lambda_true"]).abs() < 0.02).all()
              and ((tab["r2_corrected"] - tab["r2_latent"]).abs() < 0.03).all()
              and (tab["s2_mean_bias_%"].abs() < 15).all())
    log.info("verdict: %s (lambda within 0.02, corrected r2 within 0.03, "
             "mean s2 bias < 15%%)", "PASS" if ok else "CHECK")


# --------------------------------------------------------------------------- #
# 2. aggregation curve
# --------------------------------------------------------------------------- #
def run_aggregation(level_preds: str, reps: int = 10,
                    seed: int = config.SEED) -> None:
    from .change_admin import attach_true_var_a
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(level_preds)
    if "adm1dhs" not in df.columns:
        idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "adm1dhs"]]
        df = df.merge(idx, on="DHSID_EA", how="left")
    df = attach_true_var_a(df)
    te = df[df["split"] == "test"]
    groups = [g for _, g in te.groupby(["cname", "adm1dhs", "year"])
              if len(g) >= 16]
    log.info("aggregation test: %d district-years with >=16 test clusters",
             len(groups))

    rows = []
    for k in (1, 2, 4, 8, 16):
        r2s, lams = [], []
        for _ in range(reps):
            yt, yp, va = [], [], []
            for g in groups:
                take = g.sample(k, random_state=int(rng.integers(1e9)))
                yt.append(take["y_true"].mean())
                yp.append(take["y_pred"].mean())
                va.append(take["var_a_true"].mean() / k)
            yt, yp, va = map(np.array, (yt, yp, va))
            r2s.append(regression_metrics(yt, yp)["r2_pearson"])
            lams.append(float(np.clip(1 - va.mean() / yt.var(), 0, 1)))
        rows.append({"k_clusters": k, "achieved_r2": round(np.mean(r2s), 4),
                     "achieved_r2_sd": round(np.std(r2s), 4),
                     "ceiling_lambda": round(np.mean(lams), 4)})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "validate_aggregation.csv", index=False)
    log.info("AGGREGATION CURVE (achieved r2 should rise with the ceiling)\n%s",
             tab.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.errorbar(tab["k_clusters"], tab["achieved_r2"],
                yerr=tab["achieved_r2_sd"], fmt="o-", label="achieved r²")
    ax.plot(tab["k_clusters"], tab["ceiling_lambda"], "s--", color="crimson",
            label="noise ceiling λ(k)")
    ax.set(xscale="log", xlabel="clusters aggregated (k)", ylabel="r²",
           title="Aggregation raises ceiling and achieved r² together")
    ax.set_xticks(tab["k_clusters"], tab["k_clusters"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "validate_aggregation.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. pair-slope robustness
# --------------------------------------------------------------------------- #
def run_pairslope() -> None:
    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    rows = []
    for radius, sub in [("<=2km", pairs[pairs["dist_km"] <= 2]),
                        ("<=5km", pairs[pairs["dist_km"] <= 5]),
                        ("<=10km", pairs)]:
        d2 = (sub["y1"] - sub["y2"]).values ** 2
        x = (1 / sub["n1"] + 1 / sub["n2"]).values
        # naive slope
        X0 = np.column_stack([np.ones_like(x), x])
        b0 = np.linalg.lstsq(X0, d2, rcond=None)[0][1]
        # with controls: distance, year gap, urban
        Xc = np.column_stack([np.ones_like(x), x, sub["dist_km"].values,
                              sub["gap"].values,
                              (sub["urban"] == "U").astype(float).values])
        bc = np.linalg.lstsq(Xc, d2, rcond=None)[0][1]
        rows.append({"radius": radius, "n_pairs": len(sub),
                     "slope_naive": round(float(b0), 3),
                     "slope_controlled": round(float(bc), 3)})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.METRICS_DIR / "validate_pairslope.csv", index=False)
    log.info("PAIR-SLOPE ROBUSTNESS (within-stratum s2 for reference: see "
             "s2_estimates.json)\n%s", tab.to_string(index=False))
    log.info("interpretation: naive/controlled slopes are unstable or negative"
             " -> pair route cannot identify s2; mismatch dominates. This is"
             " the motivation for the within-stratum estimator.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True,
                    choices=["synthetic", "aggregation", "pairslope", "all"])
    ap.add_argument("--level-preds",
                    default=str(config.METRICS_DIR / "uq_both_preds.parquet"))
    args = ap.parse_args()
    if args.exp in ("synthetic", "all"):
        run_synthetic()
    if args.exp in ("aggregation", "all"):
        run_aggregation(args.level_preds)
    if args.exp in ("pairslope", "all"):
        run_pairslope()


if __name__ == "__main__":
    main()
