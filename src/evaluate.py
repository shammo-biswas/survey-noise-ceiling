"""
Shared evaluation: metrics, prediction tables, scatter plots, per-country
breakdowns. Imported by both the classical and the CNN trainers, and also
runnable on its own to (re)build plots from a saved predictions parquet.

Primary metric (SustainBench): r^2 = squared Pearson correlation between
predictions and labels on held-out clusters. We also report R^2 (coefficient
of determination), RMSE and MAE.

Usage (standalone, e.g. after a custom model dumps predictions):
    python -m src.evaluate --preds outputs/metrics/mymodel_preds.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from . import config
from .utils import get_logger, save_json

log = get_logger()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n < 2 or np.std(y_pred) == 0:
        r = 0.0
    else:
        r = float(pearsonr(y_true, y_pred)[0])
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) + 1e-12
    return {
        "n": int(n),
        "r2_pearson": r ** 2,          # PRIMARY SustainBench metric
        "pearson_r": r,
        "R2_determination": 1.0 - ss_res / ss_tot,
        "rmse": float(np.sqrt(ss_res / n)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
    }


def per_country_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c, g in df.groupby("cname"):
        m = regression_metrics(g["y_true"], g["y_pred"])
        m["cname"] = c
        out.append(m)
    return pd.DataFrame(out).sort_values("r2_pearson", ascending=False)


def scatter_plot(df: pd.DataFrame, title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = regression_metrics(df["y_true"], df["y_pred"])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df["y_true"], df["y_pred"], s=6, alpha=0.3, edgecolors="none")
    lo = float(min(df["y_true"].min(), df["y_pred"].min()))
    hi = float(max(df["y_true"].max(), df["y_pred"].max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel("true")
    ax.set_ylabel("predicted")
    ax.set_title(f"{title}\nr2={m['r2_pearson']:.3f}  RMSE={m['rmse']:.3f}  n={m['n']}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_predictions(preds: pd.DataFrame, model_name: str,
                         target: str = config.TARGET) -> dict:
    """`preds` needs columns: split, cname, y_true, y_pred."""
    report = {"model": model_name, "target": target, "splits": {}}
    for split in ["train", "val", "test"]:
        g = preds[preds["split"] == split]
        if len(g) == 0:
            continue
        m = regression_metrics(g["y_true"], g["y_pred"])
        report["splits"][split] = m
        log.info("[%s] %-5s  r2=%.4f  R2=%.4f  RMSE=%.4f  MAE=%.4f  (n=%d)",
                 model_name, split, m["r2_pearson"], m["R2_determination"],
                 m["rmse"], m["mae"], m["n"])
        config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        scatter_plot(g, f"{model_name} [{split}] {target}",
                     config.PLOTS_DIR / f"{model_name}_{split}_scatter.png")
        # per-country table for val/test (the interesting splits)
        if split in ("val", "test"):
            per_country_metrics(g).to_csv(
                config.METRICS_DIR / f"{model_name}_{split}_per_country.csv",
                index=False)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(config.METRICS_DIR / f"{model_name}_preds.parquet", index=False)
    save_json(report, config.METRICS_DIR / f"{model_name}_metrics.json")
    from .exp_log import append_row
    for split in ("val", "test"):
        if split in report["splits"]:
            append_row(model_name, split, "acc", report["splits"][split])
    log.info("saved metrics + plots for '%s'", model_name)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="predictions parquet")
    ap.add_argument("--name", default="custom")
    args = ap.parse_args()
    preds = pd.read_parquet(args.preds)
    evaluate_predictions(preds, args.name)


if __name__ == "__main__":
    main()
