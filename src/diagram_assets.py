"""
Schematic assets for the pipeline figure -- MECHANISM diagrams, not results.

Every panel is deliberately axis-value-free and number-free: it shows the SHAPE
of a relationship (what the computation does), never a computed finding. That
keeps the figure's "reveal the computation" convention (input bands -> conv ->
conv -> vector) consistent on the estimator and output sides.

Each panel is emitted TWICE:
    *_text     labels burned in (self-contained, for quick placement)
    *_notext   graphic only, no type at all -- set the labels in the drawing
               tool so they match the master figure's type scale
and in four formats: png / jpg (400 dpi), pdf / svg (vector; svg keeps live
text). JPG is flattened on white; every other format is transparent.

The s^2 estimator ships as SEPARATE portions, not one strip, so the arrows and
spacing can be drawn to match the encoder boxes beside it:
    estimator_stratum_urban   tight within-stratum spread (large-n clusters)
    estimator_stratum_rural   wide within-stratum spread
    estimator_slope           dispersion vs 1/n_c; the slope IS s-hat^2

    python -m src.diagram_assets
"""
from __future__ import annotations

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MPath

from . import config

OUT = config.OUTPUT_DIR / "figures" / "diagram"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito, matching src/figures.py and the pipeline figure's palette
GREEN = "#009E73"    # survey / label side
BLUE = "#0072B2"     # model / satellite side
ORANGE = "#E69F00"   # fused / loss side
GREY = "#999999"
INK = "#222222"

LW = 1.8             # one stroke weight everywhere
TEXT = True          # flipped by render_all(); guards every label

plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.grid": False,
    "savefig.dpi": 400, "svg.fonttype": "none",
})


def _txt(obj, *a, **kw):
    """Text that vanishes in the notext build."""
    return obj.text(*a, **kw) if TEXT else None


def _save(fig, name):
    suffix = "text" if TEXT else "notext"
    stem = f"{name}_{suffix}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", transparent=True,
                    bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{stem}.jpg", transparent=False, facecolor="white",
                bbox_inches="tight", pad_inches=0.03, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"  diagram/{stem}  (png jpg pdf svg)")


def _bare(ax, xlabel=None, ylabel=None):
    """Axis-free frame: L-spine, names only, never a tick value."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
        ax.spines[s].set_linewidth(1.1)
    if TEXT and xlabel:
        ax.set_xlabel(xlabel, color=INK, labelpad=3, fontsize=10)
    if TEXT and ylabel:
        ax.set_ylabel(ylabel, color=INK, labelpad=3, fontsize=10)


# ==================== 1. the s^2 estimator, in portions ==================== #
def _stratum(s2, seed, title, name):
    """One stratum: clusters scattered about their stratum mean.

    Marker AREA encodes n_c -- big clusters (many households) sit tight to the
    mean, small ones scatter. That 1/n_c pattern IS the estimand, so the panel
    shows the identifying variation instead of asserting a value.
    """
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(2.6, 1.05))
    n = rng.integers(5, 45, 11)
    d = rng.normal(0, np.sqrt(s2 / n))
    x = np.linspace(0.08, 0.92, len(n)) + rng.normal(0, .015, len(n))
    ax.axhline(0, color=INK, lw=1.2, ls="--", dashes=(3.5, 2.5))
    ax.scatter(x, d, s=6 + 2.2 * n, facecolor=GREEN, edgecolor="white",
               linewidths=0.6, alpha=.88, zorder=3)
    ax.set(xlim=(0, 1), ylim=(-1.5, 1.5))     # SHARED across both strata, so
    #                       the urban/rural spread difference is readable
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GREY)
        s.set_linewidth(0.9)
    if TEXT:
        ax.set_title(title, fontsize=9.5, color=GREEN, pad=3)
        _txt(ax, 0.985, 0.04, r"$\bar y_s$", fontsize=9.5, color=INK,
             ha="right", va="bottom", transform=ax.transAxes)
    _save(fig, name)


def estimator_strata():
    _stratum(0.9, 7, "stratum: urban · round · admin1",
             "estimator_stratum_urban")
    _stratum(5.6, 15, "stratum: rural · round · admin1",
             "estimator_stratum_rural")


def estimator_slope():
    """Demeaned dispersion vs 1/n_c. The OLS slope is s-hat^2."""
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(2.5, 1.85))
    n = rng.integers(5, 60, 90)
    x = 1.0 / n
    y = 2.3 * x + rng.normal(0, 0.012, len(x))
    ax.scatter(x, y, s=9, facecolor=GREEN, edgecolor="none", alpha=.55)
    xs = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xs, 2.3 * xs, color=INK, lw=LW, zorder=4)
    x0, x1 = 0.095, 0.160                       # rise/run triangle
    ax.plot([x0, x1], [2.3 * x0, 2.3 * x0], color=ORANGE, lw=1.3, zorder=5)
    ax.plot([x1, x1], [2.3 * x0, 2.3 * x1], color=ORANGE, lw=1.3, zorder=5)
    _txt(ax, x1 + .008, 2.3 * (x0 + x1) / 2, r"slope $=\hat{s}^2$",
         fontsize=9.5, color=ORANGE, va="center")
    ax.set(xlim=(0, 0.215), ylim=(0, 0.56))
    _bare(ax, xlabel=r"$1/n_c$", ylabel=r"$(y_c-\bar y_s)^2$")
    _save(fig, "estimator_slope")


# ===================== 2. output-box schematics (A-D) ====================== #
def out_a_ceiling():
    """Achieved r^2 rises toward the ceiling lambda(k) as clusters are pooled.

    The shaded wedge is the MODEL-ADDRESSABLE share -- headroom a better model
    could still claim. It is NOT the paper's gap (Eq. 7), which is the
    across-task difference r^2_lvl - r^2_delta; canonical keeps the two apart
    (`gap` 0.683 vs `gap_model_addressable` 0.478), so the label does too.
    """
    fig, ax = plt.subplots(figsize=(2.1, 1.5))
    k = np.linspace(0, 1, 200)
    ceil = 0.60 + 0.35 * (1 - np.exp(-3.2 * k))
    ach = 0.04 + 0.76 * (1 - np.exp(-3.0 * k ** 1.7))
    ax.fill_between(k, ach, ceil, color=ORANGE, alpha=.18, lw=0)
    ax.plot(k, ceil, color=GREEN, lw=LW)
    ax.plot(k, ach, color=BLUE, lw=LW)
    _txt(ax, 0.99, ceil[-1] + .05, r"ceiling $\lambda(k)$", color=GREEN,
         fontsize=9, ha="right")
    _txt(ax, 0.97, 0.42, r"achieved $r^2$", color=BLUE, fontsize=9, ha="right")
    ax.annotate("", xy=(0.55, ceil[110]), xytext=(0.55, ach[110]),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color=GREY))
    _txt(ax, 0.50, (ceil[110] + ach[110]) / 2, "model-\naddressable",
         color=GREY, fontsize=8.5, ha="right", va="center", linespacing=1.15)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.08))
    _bare(ax, xlabel="clusters pooled", ylabel=r"$r^2$")
    _save(fig, "out_A_ceiling")


def out_b_fusion():
    """Wide prior (satellite) + narrower likelihood (survey label) -> posterior
    narrower than BOTH, shrunk off the label toward the prior. Direction is set
    by the real mean lambda (0.81): the label dominates, so the posterior sits
    near it rather than midway."""
    fig, ax = plt.subplots(figsize=(2.1, 1.5))
    x = np.linspace(-4.2, 4.4, 500)
    g = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2)
    prior, like, post = g(-1.30, 1.70), g(1.20, 0.80), g(0.72, 0.52)
    ax.plot(x, prior, color=BLUE, lw=LW)
    ax.plot(x, like, color=GREEN, lw=LW)
    ax.fill_between(x, 0, post, color=ORANGE, alpha=.20, lw=0)
    ax.plot(x, post, color=ORANGE, lw=LW)
    ax.annotate("", xy=(0.80, 1.045), xytext=(1.20, 1.045),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=GREY))
    _txt(ax, 1.06, 1.085, "shrinkage", color=GREY, fontsize=8.5, ha="center",
         va="bottom")
    _txt(ax, -4.1, 0.76, "prior\n(satellite)", color=BLUE, fontsize=9,
         linespacing=1.1)
    _txt(ax, 2.35, 0.58, "label\n(survey)", color=GREEN, fontsize=9,
         linespacing=1.1)
    _txt(ax, -0.22, 0.36, "posterior", color=ORANGE, fontsize=9, ha="right")
    ax.set(xlim=(-4.2, 4.4), ylim=(0, 1.42))
    _bare(ax, xlabel="asset index", ylabel="density")
    _save(fig, "out_B_fusion")


def out_c_power():
    """Smallest detectable change shrinks as ~1/sqrt(k); marker = design target."""
    fig, ax = plt.subplots(figsize=(2.1, 1.5))
    k = np.linspace(0.06, 1, 300)
    ax.plot(k, 0.30 / np.sqrt(k), color=BLUE, lw=LW)
    kt, dt = 0.42, 0.30 / np.sqrt(0.42)
    ax.plot([0, kt], [dt, dt], color=GREY, lw=0.9, ls=":", dashes=(2, 2))
    ax.plot([kt, kt], [0, dt], color=GREY, lw=0.9, ls=":", dashes=(2, 2))
    ax.scatter([kt], [dt], s=62, facecolor="none", edgecolor=ORANGE, lw=1.5,
               zorder=5)
    ax.scatter([kt], [dt], s=11, color=ORANGE, zorder=6)
    _txt(ax, kt + .07, dt + .11, "design\ntarget", color=ORANGE, fontsize=9,
         linespacing=1.1)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.35))
    _bare(ax, xlabel="clusters aggregated", ylabel="detectable change")
    _save(fig, "out_C_power")


def _blob(rng, n=13, r=1.0, wob=0.20):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + rng.normal(0, wob, n))
    pts = np.c_[rr * np.cos(t), rr * np.sin(t) * 1.18]
    pts = np.r_[pts, pts[:1]]
    out = []                       # smoothed so it reads as a region, not a saw
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        for s in np.linspace(0, 1, 12, endpoint=False):
            out.append(p0 + (p1 - p0) * (3 * s ** 2 - 2 * s ** 3))
    return np.array(out)


def out_d_maps():
    """Same region twice: speckled at cluster resolution, coherent at district
    resolution. Two-tone diverging fill = sign of change. No legend, no values."""
    rng = np.random.default_rng(11)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "bo", [BLUE, "#f2f2f2", ORANGE])
    shape = _blob(rng)
    fig = plt.figure(figsize=(3.4, 1.5))
    axes = [fig.add_axes([0.00, 0.00, 0.395, 0.88]),
            fig.add_axes([0.40, 0.00, 0.395, 0.88])]

    for ax, step, title in ((axes[0], 0.15, "cluster"),
                            (axes[1], 0.42, "district")):
        clip = PathPatch(MPath(shape), transform=ax.transData,
                         facecolor="none", edgecolor="none")
        ax.add_patch(clip)
        gx = np.arange(-1.5, 1.5, step)
        gy = np.arange(-1.6, 1.6, step)
        smooth = 0.9 * np.sin(1.5 * gx[:, None]) * np.cos(1.3 * gy[None, :])
        noise = rng.normal(0, 0.85 if step < 0.3 else 0.16, smooth.shape)
        v = np.clip((smooth + noise) / 2 + 0.5, 0, 1)
        for i, X in enumerate(gx):
            for j, Y in enumerate(gy):
                p = Polygon([[X, Y], [X + step, Y], [X + step, Y + step],
                             [X, Y + step]], closed=True, lw=0,
                            facecolor=cmap(v[i, j]))
                p.set_clip_path(clip)
                ax.add_patch(p)
        ax.add_patch(PathPatch(MPath(shape), facecolor="none", edgecolor=INK,
                               lw=1.2))
        ax.set(xlim=(-1.45, 1.45), ylim=(-1.55, 1.55))
        ax.set_aspect("equal")
        ax.axis("off")
        if TEXT:
            ax.set_title(title, fontsize=9.5, color=INK, pad=2)

    # Diverging legend so the two tones stop being decorative. Ticks are in SD
    # of the change distribution -- the paper's own unit for change magnitude
    # (cf. the power table's "0.2 SD") -- because the map itself is SCHEMATIC:
    # labelling it in index points would assert values no map here measured.
    cax = fig.add_axes([0.855, 0.10, 0.045, 0.70])
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=matplotlib.colors.Normalize(-1, 1))
    cb = fig.colorbar(sm, cax=cax, ticks=[-1, 0, 1])
    cb.outline.set_linewidth(0.8)
    cb.outline.set_edgecolor(INK)
    if TEXT:
        cb.ax.set_yticklabels(["−1", "0", "+1"], fontsize=8.5, color=INK)
        cb.ax.tick_params(length=2.5, width=0.8, color=INK, pad=1.5)
        cb.set_label("change  (SD)", fontsize=8.5, color=INK, labelpad=3)
    else:
        cb.ax.set_yticks([])
    _save(fig, "out_D_maps")


PANELS = (estimator_strata, estimator_slope,
          out_a_ceiling, out_b_fusion, out_c_power, out_d_maps)


def main():
    import argparse
    global TEXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="function names to rebuild, e.g. --only out_a_ceiling")
    args = ap.parse_args()
    panels = ([globals()[n] for n in args.only] if args.only else PANELS)
    for TEXT in (True, False):
        print(f"[{'text' if TEXT else 'notext'}]")
        for fn in panels:
            fn()


if __name__ == "__main__":
    main()
