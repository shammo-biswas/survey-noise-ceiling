"""
Repeated-survey VALIDATION plots (the primary s^2 estimate now comes from
src.estimate_s2 -- the within-stratum estimator). This module overlays the
noise-model prediction s^2*(1/n1 + 1/n2) on observed cross-round disagreement
and draws the n-distribution + ceiling-vs-n curves. It reads the fitted s^2
from outputs/s2_estimates.json if present (so run src.estimate_s2 first);
otherwise it falls back to the (confounded) pair-only OLS slope for the overlay.

Because DHS resamples fresh households each round, pair disagreement is
dominated by real between-location + temporal change, so the raw pair slope is
NOT a reliable s^2 estimator -- that is exactly why estimate_s2 supersedes it.
Here it is a sanity overlay: disagreement should sit ABOVE the pure-noise line
by roughly Var(true change).

Outputs:
  outputs/plots/n_distribution.png         household-count distributions
  outputs/plots/disagreement_vs_invn.png   validation overlay
  outputs/plots/noise_floor.png            ceiling curves vs n

Usage (after src.pairing --mode repeated and src.estimate_s2):
    python -m src.repeated_surveys
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .noise_model import (attach_n, fit_s2_from_pairs, fit_s2_groups,
                          reliability, s2_for, sigma_a2)
from .utils import get_logger, load_json, save_json

log = get_logger()


def n_distribution_plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["n_hh"], bins=np.arange(0.5, 50.5), color="tab:blue")
    axes[0].set(xlabel="households per cluster (n)", ylabel="clusters",
                title=f"n distribution (median={df['n_hh'].median():.0f})")
    for lab, m, c in [("urban", df["urban"].astype(str).str.upper().str[0] == "U",
                       "tab:orange"),
                      ("rural", df["urban"].astype(str).str.upper().str[0] == "R",
                       "tab:green")]:
        axes[1].hist(df.loc[m, "n_hh"], bins=np.arange(0.5, 50.5), alpha=0.55,
                     label=lab, color=c)
    axes[1].legend()
    axes[1].set(xlabel="households per cluster (n)", title="by urban/rural")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "n_distribution.png", dpi=120)
    plt.close(fig)


def disagreement_plot(pairs: pd.DataFrame, fit: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = 1.0 / pairs["n1"].values + 1.0 / pairs["n2"].values
    d2 = (pairs["y1"].values - pairs["y2"].values) ** 2
    bins = np.quantile(x, np.linspace(0, 1, 13))
    bins = np.unique(bins)
    idx = np.digitize(x, bins[1:-1])
    bx = np.array([x[idx == b].mean() for b in range(len(bins) - 1)])
    by = np.array([d2[idx == b].mean() for b in range(len(bins) - 1)])
    bse = np.array([d2[idx == b].std() / np.sqrt(max((idx == b).sum(), 1))
                    for b in range(len(bins) - 1)])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(bx, by, yerr=bse, fmt="o", capsize=3, label="binned pairs")
    xs = np.linspace(0, x.max(), 50)
    ax.plot(xs, fit["intercept"] + fit["s2"] * xs, "r-",
            label=f"OLS: s²={fit['s2']:.3f} (t={fit['t']:.1f})")
    ax.set(xlabel="1/n₁ + 1/n₂", ylabel="mean squared disagreement (y₁−y₂)²",
           title=f"Repeated-survey disagreement vs survey size "
                 f"({fit['n_pairs']} pairs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "disagreement_vs_invn.png", dpi=120)
    plt.close(fig)


def noise_floor(df: pd.DataFrame, pairs: pd.DataFrame,
                s2_glob: float, groups: dict) -> dict:
    """Reliability + r^2 ceilings for level and change labels."""
    var_a_lvl = sigma_a2(df, s2_for(df, s2_glob, groups))
    lam_lvl = reliability(df[config.TARGET].values, var_a_lvl)

    s2_1 = s2_for(pairs.rename(columns={"n1": "n_hh"}), s2_glob, groups)
    s2_2 = s2_for(pairs.rename(columns={"n2": "n_hh"}), s2_glob, groups)
    var_a_dy = s2_1 / pairs["n1"].values + s2_2 / pairs["n2"].values
    lam_dy = reliability(pairs["dy"].values if "dy" in pairs
                         else (pairs["y2"] - pairs["y1"]).values, var_a_dy)
    out = {
        "target": config.TARGET,
        "level": {"mean_var_a": float(np.mean(var_a_lvl)),
                  "label_var": float(np.var(df[config.TARGET])),
                  "reliability": lam_lvl, "r2_ceiling": lam_lvl},
        "change": {"mean_var_a": float(np.mean(var_a_dy)),
                   "label_var": float(np.var(pairs["y2"] - pairs["y1"])),
                   "reliability": lam_dy, "r2_ceiling": lam_dy},
    }
    log.info("NOISE FLOOR  level: E[var_a]=%.4f  lambda=%.3f | "
             "change: E[var_a]=%.4f  lambda=%.3f",
             out["level"]["mean_var_a"], lam_lvl,
             out["change"]["mean_var_a"], lam_dy)
    return out


def ceiling_vs_n_plot(s2_glob: float, df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vy = float(np.var(df[config.TARGET]))
    ns = np.arange(2, 51)
    lam_lvl = 1 - (s2_glob / ns) / vy
    lam_dy = 1 - (2 * s2_glob / ns) / (2 * vy * 0.3)  # illustrative dy var
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(ns, np.clip(lam_lvl, 0, 1), label="level label ceiling")
    ax.plot(ns, np.clip(lam_dy, 0, 1), label="change label ceiling (illustr.)")
    ax.axvline(df["n_hh"].median(), color="k", ls=":", lw=1,
               label=f"median n = {df['n_hh'].median():.0f}")
    ax.set(xlabel="households per cluster (n)", ylabel="attainable r²",
           title=f"r² ceiling vs survey size (s²={s2_glob:.2f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "noise_floor.png", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(config.OUTPUT_DIR
                                           / "pairs_repeated.parquet"))
    ap.add_argument("--max-dist-km", type=float, default=None,
                    help="optionally tighten the pair radius for the fit")
    args = ap.parse_args()

    df = pd.read_csv(config.LABELS_CSV)
    df = df[df[config.TARGET].notna()].copy()
    df = attach_n(df, config.TARGET)
    pairs = pd.read_parquet(args.pairs)
    if args.max_dist_km is not None:
        pairs = pairs[pairs["dist_km"] <= args.max_dist_km]
    log.info("clusters=%d  repeated pairs=%d", len(df), len(pairs))

    n_distribution_plot(df)

    # Prefer the within-stratum estimate (src.estimate_s2) for the overlay.
    est_path = config.OUTPUT_DIR / "s2_estimates.json"
    pair_fit = fit_s2_from_pairs(pairs)
    if est_path.exists():
        est = load_json(est_path)
        s2_glob, groups = est["s2_global"], est.get("groups", {})
        overlay = {"s2": s2_glob, "intercept": pair_fit["intercept"],
                   "t": est.get("fit", {}).get("t", float("nan")),
                   "n_pairs": pair_fit["n_pairs"]}
        log.info("using within-strata s2=%.3f for overlay; raw pair slope="
                 "%.3f (confounded, for reference)", s2_glob, pair_fit["s2"])
    else:
        log.warning("no s2_estimates.json -- run src.estimate_s2 first; "
                    "using confounded pair slope for the overlay")
        s2_glob, groups = fit_s2_groups(pairs)
        overlay = pair_fit
    disagreement_plot(pairs, overlay)
    ceiling_vs_n_plot(s2_glob, df)
    log.info("validation plots written (s2_global=%.3f)", s2_glob)


if __name__ == "__main__":
    main()
