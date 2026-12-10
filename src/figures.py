"""
Publication figure generator -- paper conventions:
  * ONE panel per file (never a grid of subplots); compose in LaTeX if needed
  * NO figure titles and NO annotation text inside the axes -- the CAPTION
    carries all of that (axis labels and legends are kept; those are normal)
  * organised into subfolders: outputs/figures/{dataset,uncertainty,results}/
  * example tiles are saved as clean images with metadata in a companion CSV,
    so the caption can quote n / true / predicted / sigma without burning text
    into the image

    python -m src.figures                 # all
    python -m src.figures --group dataset # one group
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .utils import get_logger, load_json, load_npz

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = get_logger()

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#999999"}
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans", "legend.frameon": False,
})
ROOT = config.OUTPUT_DIR / "figures"
DIRS = {k: ROOT / k for k in ("dataset", "uncertainty", "results")}
for d in DIRS.values():
    (d / "tiles").mkdir(parents=True, exist_ok=True)
    (d / "bands").mkdir(parents=True, exist_ok=True)
FLAG = config.METRICS_DIR / "hybridsane_both_flag_2stage_preds.parquet"
MET = config.METRICS_DIR
COL_W, ROW_H = 3.3, 2.5          # single AAAI column ~3.3in


def _save(fig, group, name):
    p = DIRS[group] / name
    fig.savefig(f"{p}.png", bbox_inches="tight")
    fig.savefig(f"{p}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  {group}/{name}")


def _img(arr, group, name, cmap=None):
    fig = plt.figure(figsize=(2.4, 2.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr, cmap=cmap)
    ax.axis("off")
    _save(fig, group, name)


def _rgb(x):
    rgb = x[[2, 1, 0]].astype(np.float32)
    o = np.empty_like(rgb)
    for i in range(3):
        lo, hi = np.percentile(rgb[i], [2, 98])
        o[i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return np.transpose(o, (1, 2, 0))


def _band_deck(x, group, name, stretch=False, up=3, dx=56, dy=80, border=8):
    """Offset deck of all 8 bands, band 0 in front -> NIGHTLIGHTS at the back.

    Each layer is colour-mapped exactly like the per-band crops written by
    `_img` (viridis / magma, autoscaled to the band's own min-max, nearest
    upsampling), so the deck is literally those images stacked.  `stretch=True`
    swaps the autoscale for the 2-98 percentile clip used by `_rgb`.
    """
    from PIL import Image

    n, h, w = x.shape
    tile = h * up
    canvas = Image.new("RGBA", (w * up + (n - 1) * dx + 2 * border,
                                tile + (n - 1) * dy + 2 * border), (0, 0, 0, 0))
    for i in range(n - 1, -1, -1):                    # back layer drawn first
        nm = config.BAND_NAMES[i]
        a = x[i].astype(np.float32)
        lo, hi = np.percentile(a, [2, 98]) if stretch else (a.min(), a.max())
        a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
        cmap = plt.get_cmap("magma" if nm == "NIGHTLIGHTS" else "viridis")
        img = Image.fromarray((cmap(a) * 255).astype(np.uint8), "RGBA")
        img = img.resize((w * up, tile), Image.NEAREST)
        framed = Image.new("RGBA", (img.width + 2 * border,
                                    img.height + 2 * border), "white")
        framed.paste(img, (border, border))
        canvas.alpha_composite(framed, (i * dx, i * dy))
    p = DIRS[group] / name
    canvas.save(f"{p}.png")
    print(f"  {group}/{name}")


def _labels():
    d = pd.read_csv(config.LABELS_CSV)
    return d[d[config.TARGET].notna()].copy()


# ============================== DATASET ==================================== #
def dataset():
    df = _labels()
    # cluster map
    fig, ax = plt.subplots(figsize=(COL_W * 1.6, ROW_H * 1.3))
    s = ax.scatter(df.lon, df.lat, c=df[config.TARGET], s=1.2, cmap="RdYlBu",
                   alpha=0.5, linewidths=0,
                   vmin=df[config.TARGET].quantile(.02),
                   vmax=df[config.TARGET].quantile(.98))
    ax.set(xlabel="longitude (°)", ylabel="latitude (°)")
    ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(s, ax=ax, shrink=0.75)
    cb.set_label("asset index")
    _save(fig, "dataset", "cluster_map")

    # n histogram
    n = pd.to_numeric(df["n_asset"], errors="coerce").dropna().clip(1, 50)
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    ax.hist(n, bins=np.arange(0.5, 51), color=OI["blue"])
    ax.axvline(n.median(), color=OI["red"], ls="--", lw=1)
    ax.set(xlabel="households surveyed per cluster $n_c$", ylabel="clusters")
    _save(fig, "dataset", "n_histogram")

    # sigma_a = s^2/n curves
    ns = np.arange(2, 51)
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    for s2, lab, c in [(0.89, "urban", OI["orange"]), (2.30, "overall", OI["blue"]),
                       (5.56, "rural", OI["green"])]:
        ax.plot(ns, s2 / ns, color=c, lw=1.6, label=lab)
    ax.axvline(n.median(), color=OI["red"], ls="--", lw=1)
    ax.set(xlabel="households per cluster $n_c$",
           ylabel=r"label-noise variance $\sigma_a^2=s^2/n_c$")
    ax.legend()
    _save(fig, "dataset", "noise_vs_n")

    # temporal coverage
    yr = df.groupby("year").size()
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    ax.bar(yr.index, yr.values,
           color=[OI["grey"] if y < config.VIIRS_FROM_YEAR else OI["blue"]
                  for y in yr.index])
    ax.axvline(config.VIIRS_FROM_YEAR - 0.5, color=OI["red"], ls="--", lw=1)
    ax.set(xlabel="survey year", ylabel="clusters")
    _save(fig, "dataset", "temporal_coverage")

    # individual band images + rgb (diagram assets)
    idx = pd.read_parquet(config.INDEX_PARQUET)
    row = idx[idx.urban.astype(str).str.upper().str[0] == "U"].iloc[0]
    x = load_npz(row["npz_path"])
    for i, nm in enumerate(config.BAND_NAMES):
        _img(x[i], "dataset", f"bands/band_{i}_{nm}",
             cmap="magma" if nm == "NIGHTLIGHTS" else "viridis")
    _img(_rgb(x), "dataset", "bands/rgb_composite")
    _band_deck(x, "dataset", "bands/diagram_band_stack")
    _band_deck(x, "dataset", "bands/diagram_band_stack_stretched", stretch=True)


# ============================ UNCERTAINTY ================================== #
def uncertainty():
    if not FLAG.exists():
        print("  SKIP uncertainty: flagship preds missing")
        return
    d = pd.read_parquet(FLAG)
    te = d[d.split == "test"].copy()
    te["sigma_a"] = np.sqrt(te.var_a.clip(lower=0))
    te["sigma_tot"] = np.sqrt(te.var_tot.clip(lower=0))

    # sigma vs n  (anchored vs learned)
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    ax.scatter(te.n_hh, te.sigma_a, s=2, alpha=0.2, color=OI["blue"],
               linewidths=0, label=r"survey-anchored $\sigma_a=\sqrt{s^2/n_c}$")
    ax.scatter(te.n_hh, np.sqrt(te.var_e.clip(lower=0)), s=2, alpha=0.2,
               color=OI["orange"], linewidths=0, label=r"learned $\sigma_e(x)$")
    ax.set(xlabel="households per cluster $n_c$", ylabel="predictive std",
           xlim=(0, 50))
    leg = ax.legend(markerscale=4)
    _save(fig, "uncertainty", "sigma_vs_n")

    # information share
    tau2 = np.maximum(te.var_e.values, 1e-4)
    lam = tau2 / (tau2 + te.var_a.values)
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    ax.scatter(te.n_hh, 1 - lam, s=2, alpha=0.2, color=OI["green"], linewidths=0)
    ax.set(xlabel="households per cluster $n_c$",
           ylabel=r"survey information share $1-\lambda_c$", xlim=(0, 50))
    _save(fig, "uncertainty", "information_share")

    # calibration + sparsification (separate files, one panel each)
    from .uq_metrics import calibration_curve, sparsification
    models = [(FLAG.name.replace("_preds.parquet", ""), "SANE (ours)", OI["blue"]),
              ("uq_homo_lr0.0002_wd0.01_ema_fbn", "homoscedastic", OI["orange"]),
              ("uq_both_fm-vit-satmae_lr5e-05_wd0.01_ema", "SatMAE", OI["green"])]
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    for nm, lab, c in models:
        p = MET / f"{nm}_preds.parquet"
        if not p.exists():
            continue
        g = pd.read_parquet(p)
        g = g[g.split == "test"]
        cc = calibration_curve(g.y_true, g.y_pred, g.var_tot)
        ax.plot(cc.nominal, cc.empirical, "-", lw=1.4, color=c, label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="nominal coverage", ylabel="empirical coverage")
    ax.legend()
    _save(fig, "uncertainty", "calibration")

    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    for nm, lab, c in models:
        p = MET / f"{nm}_preds.parquet"
        if not p.exists():
            continue
        g = pd.read_parquet(p)
        g = g[g.split == "test"]
        sc = sparsification(g.y_true, g.y_pred, g.var_tot)
        ax.plot(sc.drop_frac, sc.model, "-", lw=1.4, color=c, label=lab)
    ax.set(xlabel="fraction of most-uncertain clusters removed", ylabel="RMSE")
    ax.legend()
    _save(fig, "uncertainty", "sparsification")

    # clean example tiles (NO text in image) + metadata csv for the caption
    idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "npz_path"]]
    m = te.merge(idx, on="DHSID_EA", how="left")
    lo = m[m.n_hh <= m.n_hh.quantile(0.15)]
    hi = m[m.n_hh >= m.n_hh.quantile(0.85)]
    picks = pd.concat([lo.nsmallest(1, "y_true"), lo.nlargest(1, "y_true"),
                       lo.sample(1, random_state=1),
                       hi.nsmallest(1, "y_true"), hi.nlargest(1, "y_true"),
                       hi.sample(1, random_state=1)]).drop_duplicates("DHSID_EA")
    rows = []
    for k, (_, r) in enumerate(picks.iterrows(), 1):
        try:
            _img(_rgb(load_npz(r.npz_path)), "uncertainty", f"tiles/tile_{k}")
        except Exception:
            continue
        rows.append({"tile": f"tile_{k}", "DHSID_EA": r.DHSID_EA,
                     "n_households": int(r.n_hh),
                     "sample": "small-n" if r.n_hh <= m.n_hh.median() else "large-n",
                     "y_true": round(float(r.y_true), 2),
                     "y_pred": round(float(r.y_pred), 2),
                     "sigma_a": round(float(r.sigma_a), 2),
                     "sigma_total": round(float(r.sigma_tot), 2)})
    md = pd.DataFrame(rows)
    md.to_csv(DIRS["uncertainty"] / "tiles" / "tiles_metadata.csv", index=False)
    print("  uncertainty/tiles/tiles_metadata.csv  <- quote these in the caption")
    print(md.to_string(index=False))


# ============================== RESULTS ==================================== #
def results():
    can = load_json(MET / "ceilings_canonical.json")
    band = pd.DataFrame(can["s2_band"]).set_index("band")

    # two-scale change
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    x = [0, 1]
    ax.bar(x, [can["change_cluster"]["r2"], can["change_district"]["r2"]],
           width=0.45, color=OI["blue"], zorder=3)
    ax.hlines(band.loc["point", "ceiling_change_cluster"], -0.25, 0.25,
              color=OI["red"], lw=1.6)
    ax.fill_between([-0.25, 0.25], band.ceiling_change_cluster.min(),
                    band.ceiling_change_cluster.max(), color=OI["red"], alpha=0.15)
    ax.hlines(band.loc["point", "ceiling_change_district"], 0.75, 1.25,
              color=OI["red"], lw=1.6)
    ax.set_xticks(x, ["cluster", "district"])
    ax.set(ylabel="change-task $r^2$", ylim=(0, 1.02))
    _save(fig, "results", "two_scale_change")

    # aggregation curve
    t = pd.read_csv(MET / "validate_aggregation.csv")
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    ax.errorbar(t.k_clusters, t.achieved_r2, yerr=t.achieved_r2_sd, fmt="o-",
                ms=3, lw=1.4, capsize=2, color=OI["blue"], label="achieved $r^2$")
    ax.plot(t.k_clusters, t.ceiling_lambda, "s--", ms=3, lw=1.2, color=OI["red"],
            label=r"noise ceiling $\lambda(k)$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(t.k_clusters)
    ax.set_xticklabels(t.k_clusters)
    ax.set(xlabel="clusters aggregated per unit $k$", ylabel="$r^2$")
    ax.legend()
    _save(fig, "results", "aggregation_curve")

    # leaderboard (accuracy)
    df = pd.read_csv(config.OUTPUT_DIR / "experiment_log.csv")
    te = df[df.split == "test"]
    want = {"mosaiks": "MOSAIKS", "baseline_rf": "random forest",
            "uq_both_fm-vit-satmae_lr5e-05_wd0.01_ema": "SatMAE",
            "uq_homo_lr0.0002_wd0.01_ema_fbn": "ResNet-18",
            "featsane_both_dino+spec_flag_2stage": "DINOv3 + stats",
            "hybridsane_both_flag_2stage": "DINOv3 + spectral CNN (ours)"}
    rows = []
    for k, lab in want.items():
        r = te[te.name == k].r2.dropna()
        if len(r):
            rows.append({"lab": lab, "r2": r.iloc[-1]})
    tt = pd.DataFrame(rows).sort_values("r2")
    fig, ax = plt.subplots(figsize=(COL_W * 1.25, ROW_H))
    ax.barh(tt.lab, tt.r2,
            color=[OI["blue"] if "ours" in l else OI["grey"] for l in tt.lab])
    ax.set(xlabel="test $r^2$", xlim=(0.4, 0.78))
    ax.grid(axis="y", alpha=0)
    _save(fig, "results", "leaderboard")

    # district change scatter
    p = MET / "delta_admin_difflevels_preds.parquet"
    if p.exists():
        g = pd.read_parquet(p)
        g = g[g.split == "test"]
        fig, ax = plt.subplots(figsize=(COL_W, COL_W))
        ax.scatter(g.y_true, g.y_pred, s=8, alpha=0.45, color=OI["blue"],
                   linewidths=0)
        lo = float(min(g.y_true.min(), g.y_pred.min()))
        hi = float(max(g.y_true.max(), g.y_pred.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set(xlabel="true district asset change",
               ylabel="predicted district change")
        _save(fig, "results", "district_change_scatter")

    # power curve
    pw = MET / "power_analysis.csv"
    if pw.exists():
        t = pd.read_csv(pw)
        fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
        ax.plot(t.change_SD, t.min_clusters_k, "o-", ms=3, lw=1.4,
                color=OI["blue"])
        ax.set(xlabel="true change to detect (SD)", yscale="log",
               ylabel="min clusters to aggregate")
        _save(fig, "results", "power_curve")

    # fusion: posterior weights + revisit MSE (two separate single panels)
    fu = list(MET.glob("fusion_hybridsane*_level.parquet"))
    if fu:
        d = pd.read_parquet(fu[0])
        fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
        ax.hist(d.lam, bins=40, color=OI["blue"])
        ax.set(xlabel=r"posterior weight on the survey label $\lambda_c$",
               ylabel="clusters")
        _save(fig, "results", "fusion_weights")
    fm = list(MET.glob("fusion_hybridsane*_level_metrics.json"))
    if fm:
        r = load_json(fm[0])["revisit"]
        fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
        ks = ["raw", "satellite", "fused"]
        ax.bar(["survey", "satellite", "fused"], [r["mse"][k] for k in ks],
               color=[OI["grey"], OI["orange"], OI["blue"]])
        ax.set(ylabel="MSE vs independent revisit label")
        _save(fig, "results", "fusion_revisit_mse")


GROUPS = {"dataset": dataset, "uncertainty": uncertainty, "results": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default=None, choices=list(GROUPS))
    args = ap.parse_args()
    todo = {args.group: GROUPS[args.group]} if args.group else GROUPS
    print(f"writing figures -> {ROOT}/{{dataset,uncertainty,results}}")
    for g, fn in todo.items():
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"  SKIP {g}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
