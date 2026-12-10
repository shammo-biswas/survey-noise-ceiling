"""
The centerpiece analysis: noise ceilings, attenuation-corrected r^2, and the
decomposition of the spatial-vs-temporal gap into irreducible label noise vs
model-addressable error.

Inputs (test split only):
  - a LEVEL predictions parquet  (from src.train_uq; has var_a per cluster)
  - a DELTA predictions parquet  (from src.train_delta; has var_a per pair)

For each: reliability lambda = 1 - E[var_a]/Var(y_true), the r^2 ceiling
(= lambda), observed r^2, corrected r^2 = r^2/lambda; then the exact identity
    r2_lvl - r2_dy = r2c_lvl*(lam_lvl - lam_dy)   [noise-irreducible]
                   + (r2c_lvl - r2c_dy)*lam_dy    [model-addressable]

Outputs: outputs/metrics/gap_decomposition.json + outputs/plots/gap_decomposition.png

Usage:
    python -m src.ceiling --level outputs/metrics/uq_both_preds.parquet \
                          --delta outputs/metrics/delta_both_nn_time_preds.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .evaluate import regression_metrics
from .noise_model import gap_decomposition, reliability
from .utils import get_logger, save_json

log = get_logger()


def _stats(path: str, label: str) -> tuple[float, float, dict]:
    df = pd.read_parquet(path)
    te = df[df["split"] == "test"]
    if "var_a" not in te or (te["var_a"] == 0).all():
        raise SystemExit(f"{path} has no survey variance column var_a -- "
                         "use preds from an anchored/both run")
    r2 = regression_metrics(te["y_true"], te["y_pred"])["r2_pearson"]
    lam = reliability(te["y_true"].values, te["var_a"].values)
    info = {"n_test": int(len(te)), "r2_obs": r2, "lambda": lam,
            "r2_ceiling": lam, "r2_corrected": r2 / max(lam, 1e-12),
            "mean_var_a": float(te["var_a"].mean()),
            "label_var": float(np.var(te["y_true"]))}
    log.info("%s: r2=%.4f ceiling=%.4f corrected=%.4f (n=%d)",
             label, r2, lam, info["r2_corrected"], len(te))
    return r2, lam, info


def figure(dec: dict, lvl: dict, dy: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # left: achieved vs ceiling, level and change
    labels = ["level", "change"]
    obs = [lvl["r2_obs"], dy["r2_obs"]]
    ceil = [lvl["r2_ceiling"], dy["r2_ceiling"]]
    corr = [lvl["r2_corrected"], dy["r2_corrected"]]
    x = np.arange(2)
    axes[0].bar(x - 0.18, obs, width=0.36, label="observed r²", color="tab:blue")
    axes[0].bar(x + 0.18, corr, width=0.36, label="attenuation-corrected r²",
                color="tab:cyan")
    for i, c in enumerate(ceil):
        axes[0].hlines(c, i - 0.42, i + 0.42, colors="crimson", ls="--",
                       label="noise ceiling" if i == 0 else None)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("r² (Pearson²)")
    axes[0].set_title("Achieved vs attainable")
    axes[0].legend(loc="upper right", fontsize=8)

    # right: gap decomposition stacked bar
    axes[1].bar(["temporal gap"], [dec["gap_noise_irreducible"]],
                color="crimson", label="irreducible (survey noise)")
    axes[1].bar(["temporal gap"], [dec["gap_model_addressable"]],
                bottom=[dec["gap_noise_irreducible"]], color="tab:blue",
                label="model-addressable")
    axes[1].set_ylabel("r² gap (level − change)")
    axes[1].set_title(f"Gap decomposition: {100*dec['noise_share_of_gap']:.0f}% "
                      "of the gap is survey noise")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "gap_decomposition.png", dpi=150)
    plt.close(fig)
    log.info("wrote %s", config.PLOTS_DIR / "gap_decomposition.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, help="level preds parquet")
    ap.add_argument("--delta", required=True, help="delta preds parquet")
    args = ap.parse_args()

    r2_lvl, lam_lvl, lvl = _stats(args.level, "level")
    r2_dy, lam_dy, dy = _stats(args.delta, "change")
    dec = gap_decomposition(r2_lvl, lam_lvl, r2_dy, lam_dy)
    log.info("gap=%.4f  noise-irreducible=%.4f (%.0f%%)  model=%.4f",
             dec["gap"], dec["gap_noise_irreducible"],
             100 * dec["noise_share_of_gap"], dec["gap_model_addressable"])
    save_json({"level": lvl, "change": dy, "decomposition": dec},
              config.METRICS_DIR / "gap_decomposition.json")
    figure(dec, lvl, dy)


if __name__ == "__main__":
    main()
