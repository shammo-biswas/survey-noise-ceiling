"""
Uncertainty-quantification evaluation: NLL, calibration (ECE / coverage),
sparsification (AUSE), and subgroup breakdowns.

Works on a predictions table with columns:
    split, cname, y_true, y_pred, var_a, var_e, var_tot
    (+ optional: urban, year, n_hh, DHSID_EA)
var_a  = survey-design aleatoric variance sigma_a^2(n) (may be 0)
var_e  = model variance (learned head / ensemble spread / MC-dropout)
var_tot= total predictive variance used for all probabilistic metrics.

All probabilistic metrics assume a Gaussian predictive distribution
N(y_pred, var_tot) -- the standard assumption for heteroscedastic regression.

Usage (standalone):
    python -m src.uq_metrics --preds outputs/metrics/uq_anchored_preds.parquet --name uq_anchored
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config
from .evaluate import regression_metrics
from .utils import get_logger, save_json

log = get_logger()

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Scalar metrics
# --------------------------------------------------------------------------- #
def gaussian_nll(y, mu, var) -> float:
    y, mu, var = (np.asarray(a, float) for a in (y, mu, var))
    var = np.maximum(var, _EPS)
    return float(np.mean(0.5 * np.log(2 * np.pi * var)
                         + 0.5 * (y - mu) ** 2 / var))


def coverage(y, mu, var, level: float = config.COVERAGE_LEVEL) -> float:
    """Empirical coverage of the central `level` interval."""
    z = norm.ppf(0.5 + level / 2)
    sd = np.sqrt(np.maximum(np.asarray(var, float), _EPS))
    inside = np.abs(np.asarray(y, float) - np.asarray(mu, float)) <= z * sd
    return float(np.mean(inside))


def interval_width(var, level: float = config.COVERAGE_LEVEL) -> float:
    z = norm.ppf(0.5 + level / 2)
    return float(np.mean(2 * z * np.sqrt(np.maximum(np.asarray(var, float), _EPS))))


def ece_regression(y, mu, var, n_levels: int = config.ECE_BINS) -> float:
    """Expected calibration error over central-interval confidence levels.

    For each nominal level p in a uniform grid, compare empirical coverage of
    the central p-interval to p; ECE = mean absolute gap. 0 = perfectly
    calibrated Gaussian intervals.
    """
    levels = np.linspace(0.05, 0.95, n_levels)
    gaps = [abs(coverage(y, mu, var, p) - p) for p in levels]
    return float(np.mean(gaps))


def calibration_curve(y, mu, var, n_levels: int = 19) -> pd.DataFrame:
    levels = np.linspace(0.05, 0.95, n_levels)
    return pd.DataFrame({
        "nominal": levels,
        "empirical": [coverage(y, mu, var, p) for p in levels],
    })


def sparsification(y, mu, var, steps: int = config.SPARSIFICATION_STEPS,
                   metric: str = "rmse") -> pd.DataFrame:
    """Error on the retained set as the most-uncertain fraction is dropped.

    Ranks by predicted var (model) and by |error| (oracle). AUSE = area
    between the two curves after normalising by the full-set error.
    """
    y, mu, var = (np.asarray(a, float) for a in (y, mu, var))
    err = np.abs(y - mu)

    def _curve(order):
        vals = []
        for f in np.linspace(0, 0.9, steps + 1):
            keep = order[: max(int(round((1 - f) * len(y))), 2)]
            if metric == "rmse":
                vals.append(float(np.sqrt(np.mean((y[keep] - mu[keep]) ** 2))))
            else:  # r2
                vals.append(regression_metrics(y[keep], mu[keep])["r2_pearson"])
        return np.array(vals)

    fracs = np.linspace(0, 0.9, steps + 1)
    model_curve = _curve(np.argsort(var))   # keep least-uncertain first
    oracle_curve = _curve(np.argsort(err))  # oracle: keep smallest errors first
    return pd.DataFrame({"drop_frac": fracs, "model": model_curve,
                         "oracle": oracle_curve})


def ause(y, mu, var, steps: int = config.SPARSIFICATION_STEPS) -> float:
    c = sparsification(y, mu, var, steps=steps, metric="rmse")
    base = max(c["model"].iloc[0], _EPS)
    return float(np.trapezoid((c["model"] - c["oracle"]) / base, c["drop_frac"]))


def uq_metrics(y, mu, var) -> dict:
    m = regression_metrics(y, mu)
    m.update({
        "nll": gaussian_nll(y, mu, var),
        "ece": ece_regression(y, mu, var),
        f"coverage{int(config.COVERAGE_LEVEL*100)}": coverage(y, mu, var),
        "interval_width": interval_width(var),
        "ause": ause(y, mu, var),
        "mean_var": float(np.mean(var)),
    })
    return m


# --------------------------------------------------------------------------- #
# Subgroups
# --------------------------------------------------------------------------- #
def _subgroups(g: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    if "urban" in g:
        u = g["urban"].astype(str).str.upper().str[0]
        out["urban"] = u == "U"
        out["rural"] = u == "R"
    q = g["y_true"].quantile(0.2)
    out["poorest20"] = g["y_true"] <= q
    if "year" in g:
        out["dmsp_era"] = g["year"] < config.VIIRS_FROM_YEAR
        out["viirs_era"] = g["year"] >= config.VIIRS_FROM_YEAR
    if "n_hh" in g:                       # survey-size quartiles
        lo, hi = g["n_hh"].quantile([0.25, 0.75])
        out["smallest_n25"] = g["n_hh"] <= lo
        out["largest_n25"] = g["n_hh"] >= hi
    if "gap" in g:                        # change task: time-gap halves
        med = g["gap"].median()
        out["short_gap"] = g["gap"] <= med
        out["long_gap"] = g["gap"] > med
    return out


def conformal_factor(val: pd.DataFrame,
                     level: float = config.COVERAGE_LEVEL) -> float:
    """Split-conformal scale factor from the val split: q = the `level`
    quantile of |y - mu| / sigma. Intervals mu +/- q*sigma then carry a
    finite-sample marginal coverage guarantee (exchangeability)."""
    sd = np.sqrt(np.maximum(val["var_tot"].values, _EPS))
    scores = np.abs(val["y_true"].values - val["y_pred"].values) / sd
    n = len(scores)
    q = np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n))
    return float(q)


def subgroup_table(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, mask in _subgroups(g).items():
        sub = g[mask]
        if len(sub) < 30:
            continue
        m = uq_metrics(sub["y_true"], sub["y_pred"], sub["var_tot"])
        m["subgroup"] = name
        rows.append(m)
    m = uq_metrics(g["y_true"], g["y_pred"], g["var_tot"])
    m["subgroup"] = "all"
    rows.insert(0, m)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Full report
# --------------------------------------------------------------------------- #
def _plots(g: pd.DataFrame, name: str, split: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    cc = calibration_curve(g["y_true"], g["y_pred"], g["var_tot"])
    axes[0].plot(cc["nominal"], cc["empirical"], "o-", ms=3)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="nominal coverage", ylabel="empirical coverage",
                title=f"calibration ({split})")
    sc = sparsification(g["y_true"], g["y_pred"], g["var_tot"])
    axes[1].plot(sc["drop_frac"], sc["model"], "o-", ms=3, label="by predicted var")
    axes[1].plot(sc["drop_frac"], sc["oracle"], "s--", ms=3, label="oracle")
    axes[1].set(xlabel="fraction dropped (most uncertain)", ylabel="RMSE",
                title=f"sparsification ({split})")
    axes[1].legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / f"{name}_{split}_uq.png", dpi=120)
    plt.close(fig)


def evaluate_uq_predictions(preds: pd.DataFrame, name: str) -> dict:
    """Full UQ report: overall + subgroup metrics per split, plots, CSVs.
    Also reports split-conformal coverage/width (factor fitted on val)."""
    if "var_tot" not in preds:
        raise ValueError("preds needs a var_tot column")
    report = {"model": name, "splits": {}}
    va = preds[preds["split"] == "val"]
    q_conf = conformal_factor(va) if len(va) >= 100 else None
    if q_conf is not None:
        report["conformal_factor"] = q_conf
    for split in ["train", "val", "test"]:
        g = preds[preds["split"] == split]
        if len(g) < 30:
            continue
        tab = subgroup_table(g)
        tab.insert(0, "split", split)
        tab.to_csv(config.METRICS_DIR / f"{name}_{split}_uq_subgroups.csv",
                   index=False)
        report["splits"][split] = tab[tab["subgroup"] == "all"].iloc[0].to_dict()
        if q_conf is not None:
            var_c = g["var_tot"] * q_conf ** 2
            report["splits"][split]["conformal_cov"] = coverage(
                g["y_true"], g["y_pred"], var_c)
            report["splits"][split]["conformal_width"] = interval_width(var_c)
        _plots(g, name, split)
        log.info("[%s] %-5s r2=%.4f NLL=%.4f ECE=%.4f cov90=%.3f AUSE=%.4f",
                 name, split,
                 report["splits"][split]["r2_pearson"],
                 report["splits"][split]["nll"],
                 report["splits"][split]["ece"],
                 report["splits"][split][f"coverage{int(config.COVERAGE_LEVEL*100)}"],
                 report["splits"][split]["ause"])
    preds.to_parquet(config.METRICS_DIR / f"{name}_preds.parquet", index=False)
    save_json(report, config.METRICS_DIR / f"{name}_uq_metrics.json")
    from .exp_log import append_row
    for split in ("val", "test"):
        if split in report["splits"]:
            append_row(name, split, "uq", report["splits"][split])
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--name", default="custom_uq")
    args = ap.parse_args()
    evaluate_uq_predictions(pd.read_parquet(args.preds), args.name)


if __name__ == "__main__":
    main()
