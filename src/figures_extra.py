"""Supplement figures: cluster-change scatter, LSMS 1/n law, semivariogram.

    python -m src.figures_extra
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .figures import COL_W, OI, ROW_H, _save

import matplotlib.pyplot as plt

MET = config.METRICS_DIR


def _binned(x, y, nbin=12):
    """Conditional mean of y in equal-count bins of x, with standard errors."""
    q = np.quantile(x, np.linspace(0, 1, nbin + 1))
    q[-1] += 1e-9
    idx = np.digitize(x, q[1:-1])
    cx, cy, se = [], [], []
    for b in range(nbin):
        m = idx == b
        if m.sum() < 5:
            continue
        cx.append(float(np.mean(x[m])))
        cy.append(float(np.mean(y[m])))
        se.append(float(np.std(y[m], ddof=1) / np.sqrt(m.sum())))
    return np.array(cx), np.array(cy), np.array(se)


def _scatter_panel(ax, d, title, lam, ms, alpha):
    x = d.y_true.values.astype(float)
    y = d.y_pred.values.astype(float)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    slope = float(np.polyfit(x, y, 1)[0])
    lo, hi = np.percentile(x, [0.5, 99.5])
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    ax.axhline(0, color=OI["grey"], lw=0.6, zorder=1)
    ax.axvline(0, color=OI["grey"], lw=0.6, zorder=1)
    ax.scatter(x, y, s=ms, alpha=alpha, color=OI["blue"], linewidths=0,
               zorder=2, rasterized=True)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9, zorder=4, label="identity")
    cx, cy, se = _binned(x, y)
    ax.errorbar(cx, cy, yerr=1.96 * se, fmt="o-", ms=3.4, lw=1.4, capsize=2,
                color=OI["orange"], zorder=5, label="binned mean (95% CI)")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), title=title)
    ax.set_aspect("equal", adjustable="box")
    ax.title.set_size(9)
    ax.text(0.035, 0.965,
            f"$r^2$ = {r2:.3f}\n$\\lambda$ = {lam:.3f}\nslope = {slope:.2f}\n"
            f"$n$ = {len(d):,}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            linespacing=1.45,
            bbox=dict(fc="white", ec=OI["grey"], lw=0.5, alpha=0.85,
                      boxstyle="round,pad=0.35"))
    return r2


def cluster_change_scatter():
    """Two-scale change result: cluster vs district, identical treatment."""
    lam = json.load(open(MET / "ceilings_canonical.json"))
    cl = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet")
    di = pd.read_parquet(MET / "delta_admin_difflevels_preds.parquet")
    cl, di = cl[cl.split == "test"], di[di.split == "test"]

    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2.05, COL_W * 1.06))
    r_cl = _scatter_panel(axes[0], cl, "cluster scale", lam["change_cluster"]["lambda"], 3.5, 0.13)
    r_di = _scatter_panel(axes[1], di, "district scale", lam["change_district"]["lambda"], 16, 0.55)
    for ax in axes:
        ax.set_xlabel("true asset change")
    axes[0].set_ylabel("predicted asset change")
    axes[0].legend(loc="lower right", fontsize=7)
    print(f"  cluster r2 = {r_cl:.4f} (n={len(cl)}) | "
          f"district r2 = {r_di:.4f} (n={len(di)})")
    _save(fig, "results", "cluster_change_scatter")


def lsms_1overn():
    """Observed vs predicted within-EA variance of the mean against 1/n."""
    v = json.load(open(MET / "lsms_validation.json"))
    c = pd.DataFrame(v["V1b_subsampling_1_over_n_law"]["curve"])
    s2_est = v["V1b_subsampling_1_over_n_law"]["s2_from_subsampling_slope"]
    s2_true = v["V1b_subsampling_1_over_n_law"]["s2_true_within_ea"]

    # subsampling n of N households gives Var = s^2 (1/n - 1/N), so the
    # abscissa carries the finite-population term; recover it from the pinned
    # predictions rather than assuming a common N.
    x = c["var_predicted"] / s2_est

    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    xs = np.linspace(0, x.max() * 1.10, 50)
    ax.plot(xs, s2_true * xs, color=OI["grey"], lw=1.1, ls="--", zorder=2,
            label=fr"true within-EA $s^2={s2_true:.3f}$")
    ax.plot(xs, s2_est * xs, color=OI["blue"], lw=1.5, zorder=3,
            label=fr"fitted slope $\hat{{s}}^2={s2_est:.3f}$")
    ax.scatter(x, c["var_observed"], s=36, color=OI["orange"], zorder=5,
               edgecolor="white", linewidths=0.6, label="observed")
    for xi, yi, n in zip(x, c["var_observed"], c["n"]):
        ax.annotate(f"$n={n}$", (xi, yi), textcoords="offset points",
                    xytext=(5, -10), fontsize=7, color=OI["grey"])
    ax.set(xlabel=r"$1/n - 1/N$", ylabel="variance of the EA mean",
           xlim=(0, x.max() * 1.10), ylim=(0, None))
    ax.legend(loc="upper left")
    _save(fig, "results", "lsms_1overn")


def semivariogram():
    """Raw / sampling / spatial components with the displacement radius."""
    jit = pd.read_csv(MET / "robust_jitter.csv").set_index("group")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2.05, ROW_H),
                             sharey=True)
    for ax, (tag, grp) in zip(axes, [("U", "urban"), ("R", "rural")]):
        d = pd.read_csv(MET / f"semivariogram_{tag}.csv")
        ax.plot(d.lag_km, d.semivariance, color=OI["grey"], lw=1.4,
                marker="o", ms=3, label=r"raw $\gamma(h)$")
        ax.plot(d.lag_km, d.sampling, color=OI["green"], lw=1.4,
                label="survey-sampling part")
        ax.plot(d.lag_km, d.spatial, color=OI["blue"], lw=1.6,
                label="spatial residual")
        h = float(jit.loc[grp, "radius_km"])
        s = float(jit.loc[grp, "sigma_disp2_bound"])
        ax.axvline(h, color=OI["red"], lw=1.0, ls="--")
        ax.plot([h], [s], marker="o", ms=6, mfc="none", mec=OI["red"],
                mew=1.4, zorder=6)
        ax.annotate(fr"$\hat\sigma^2_{{disp}}={s:.3f}$", (h, s),
                    textcoords="offset points", xytext=(7, -3),
                    fontsize=7.5, color=OI["red"])
        ax.set(xlabel="lag $h$ (km)", title=f"{grp}  ($h^*={h:g}$ km)")
        ax.title.set_size(9)
    axes[0].set_ylabel("semivariance")
    axes[0].legend(loc="upper left", fontsize=7)
    _save(fig, "results", "semivariogram")


def main():
    cluster_change_scatter()
    lsms_1overn()
    semivariogram()


if __name__ == "__main__":
    main()
