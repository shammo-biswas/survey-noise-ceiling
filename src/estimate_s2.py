"""
Estimate the within-cluster household variance s^2 from the labels CSV alone,
using the within-stratum variance-components estimator (noise_model.
fit_s2_within_strata). This is the PRIMARY, labels-only route -- it writes
outputs/s2_estimates.json, which every downstream step (route "prior") reads.

Why this and not the repeated-survey pair regression: DHS re-surveys sample
fresh households, so cross-round pair disagreement is dominated by real
between-location + temporal change and yields a confounded (often negative)
s^2. The within-stratum estimator is cross-sectional (single survey round per
stratum), so real change cannot leak into the slope; the 1/n scaling of
cluster-mean dispersion inside a country x urban x year x admin1 stratum
isolates the survey-design noise.

Outputs:
  outputs/s2_estimates.json     s2 global + per-(country|urban) groups + fit
  outputs/metrics/noise_floor.json   reliability lambda + r^2 ceilings
  outputs/plots/s2_by_group.png      per-country s^2

Usage:
    python -m src.estimate_s2
    python -m src.estimate_s2 --min-stratum 10
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .noise_model import (attach_n, fit_s2_within_strata, reliability, s2_for,
                          sigma_a2)
from .utils import get_logger, save_json

log = get_logger()


def noise_floor(df: pd.DataFrame, s2_glob: float, groups: dict,
                var_dy: float | None = None) -> dict:
    var_a_lvl = sigma_a2(df, s2_for(df, s2_glob, groups))
    lam_lvl = reliability(df[config.TARGET].values, var_a_lvl)
    out = {"target": config.TARGET, "s2_global": s2_glob,
           "level": {"mean_var_a": float(np.mean(var_a_lvl)),
                     "label_var": float(np.var(df[config.TARGET])),
                     "reliability": lam_lvl, "r2_ceiling": lam_lvl}}
    if var_dy is not None:
        # change label carries s1^2/n1 + s2^2/n2; approximate with 2*E[s^2/n]
        mean_va_dy = 2.0 * float(np.mean(var_a_lvl))
        lam_dy = float(np.clip(1 - mean_va_dy / max(var_dy, 1e-9), 0, 1))
        out["change"] = {"mean_var_a": mean_va_dy, "label_var": var_dy,
                         "reliability": lam_dy, "r2_ceiling": lam_dy}
        log.info("NOISE FLOOR  level lambda=%.3f | change lambda=%.3f "
                 "(ceiling=%.3f)", lam_lvl, lam_dy, lam_dy)
    else:
        log.info("NOISE FLOOR  level lambda=%.3f (change needs pairs)", lam_lvl)
    return out


def plot_groups(fit: dict) -> None:
    groups = fit.get("groups", {})
    if not groups:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sorted(groups.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(6, max(4, len(items) * 0.16)))
    ax.barh(range(len(vals)), vals, color="tab:purple")
    ax.axvline(fit["s2"], color="k", ls="--", lw=1,
               label=f"global s²={fit['s2']:.2f}")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=5)
    ax.set_xlabel("s²  (within-cluster household variance)")
    ax.set_title("Per country×urban s² (shrunk)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "s2_by_group.png", dpi=120)
    plt.close(fig)


def bootstrap_ci(df: pd.DataFrame, min_stratum: int, n_boot: int,
                 seed: int = config.SEED) -> dict:
    """Stratum-level bootstrap CI for s^2 and the level reliability lambda.

    Resamples whole strata (the exchangeable unit of the within estimator)
    with replacement; reports 2.5/97.5 percentiles.
    """
    d = attach_n(df, config.TARGET).copy()
    d["U"] = d["urban"].astype(str).str.upper().str[0]
    adm = d["adm1dhs"].astype(str) if "adm1dhs" in d else "0"
    d["stratum"] = (d["cname"].astype(str) + "|" + d["U"] + "|"
                    + d["year"].astype(str) + "|" + adm)
    strata = d["stratum"].unique()
    rng = np.random.default_rng(seed)
    groups = dict(tuple(d.groupby("stratum")))
    vy = float(np.var(d[config.TARGET]))
    mean_inv_n = float((1.0 / d["n_hh"]).mean())
    s2s, lams = [], []
    for _ in range(n_boot):
        take = rng.choice(strata, size=len(strata), replace=True)
        boot = pd.concat([groups[s] for s in take], ignore_index=True)
        f = fit_s2_within_strata(boot, config.TARGET, min_stratum, quiet=True)
        s2s.append(f["s2"])
        lams.append(1 - config.DEFF * f["s2"] * mean_inv_n / vy)
    lo, hi = np.percentile(s2s, [2.5, 97.5])
    llo, lhi = np.percentile(lams, [2.5, 97.5])
    return {"n_boot": n_boot, "s2_ci": [float(lo), float(hi)],
            "lambda_level_ci": [float(llo), float(lhi)]}


def per_country_table(df: pd.DataFrame, min_stratum: int) -> pd.DataFrame:
    rows = []
    d = attach_n(df, config.TARGET)
    for c, g in d.groupby("cname"):
        if len(g) < 300:
            continue
        f = fit_s2_within_strata(g, config.TARGET, min_stratum, quiet=True)
        if f["n_strata"] < 10:
            continue
        vy = float(np.var(g[config.TARGET]))
        lam = float(np.clip(
            1 - config.DEFF * f["s2"] * (1.0 / g["n_hh"]).mean() / vy, 0, 1))
        rows.append({"cname": c, "s2": round(f["s2"], 3),
                     "t": round(f.get("t", np.nan), 1),
                     "n_clusters": f["n_clusters"],
                     "lambda_level": round(lam, 3)})
    tab = pd.DataFrame(rows).sort_values("s2")
    tab.to_csv(config.METRICS_DIR / "s2_per_country.csv", index=False)
    log.info("per-country s2: median=%.2f  IQR=[%.2f, %.2f]  (%d countries) "
             "-> s2_per_country.csv", tab["s2"].median(),
             tab["s2"].quantile(.25), tab["s2"].quantile(.75), len(tab))
    return tab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-stratum", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="bootstrap reps for CIs (0 = skip)")
    ap.add_argument("--pairs", default=str(config.OUTPUT_DIR
                                           / "pairs_repeated.parquet"),
                    help="optional: repeated pairs, only to get Var(dy) for "
                         "the change ceiling")
    args = ap.parse_args()

    df = pd.read_csv(config.LABELS_CSV)
    df = df[df[config.TARGET].notna()].copy()
    df = attach_n(df, config.TARGET)

    fit = fit_s2_within_strata(df, config.TARGET, args.min_stratum)
    s2_glob, groups = fit["s2"], fit.get("groups", {})
    verdict = "GO" if (fit["s2"] > 0.05 and fit.get("t", 0) > 3) else "INVESTIGATE"
    log.info("GO/NO-GO (within-strata): s2=%.3f  t=%.1f  ->  %s",
             fit["s2"], fit.get("t", float("nan")), verdict)

    ci = {}
    if args.bootstrap > 0:
        ci = bootstrap_ci(df, args.min_stratum, args.bootstrap)
        log.info("bootstrap (%d reps): s2 95%% CI=[%.2f, %.2f]  "
                 "lambda_level CI=[%.3f, %.3f]", ci["n_boot"],
                 *ci["s2_ci"], *ci["lambda_level_ci"])
    per_country_table(df, args.min_stratum)

    save_json({"route": "within_strata", "s2_global": s2_glob,
               "groups": groups, "fit": fit, "verdict": verdict,
               "deff": config.DEFF, "bootstrap": ci},
              config.OUTPUT_DIR / "s2_estimates.json")
    log.info("wrote %s", config.OUTPUT_DIR / "s2_estimates.json")

    var_dy = None
    try:
        pairs = pd.read_parquet(args.pairs)
        var_dy = float(np.var(pairs["y2"] - pairs["y1"]))
    except FileNotFoundError:
        log.info("no repeated pairs yet; skipping change ceiling")
    nf = noise_floor(df, s2_glob, groups, var_dy)
    nf["verdict"] = verdict
    nf["fit"] = fit
    save_json(nf, config.METRICS_DIR / "noise_floor.json")
    plot_groups(fit)


if __name__ == "__main__":
    main()
