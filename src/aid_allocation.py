"""
Policy simulation: does calibrated uncertainty help aid targeting?

Setup: a budget of K clusters (a fraction of the test split) receives aid.
The planner wants to reach the truly poorest quintile. Strategies:
    point   -- fund the K clusters with lowest predicted wealth
    lcb     -- fund lowest mu - z*sigma (pessimistic: uncertain clusters that
               might be very poor are prioritised)
    ucb     -- lowest mu + z*sigma (optimistic control)
    random  -- floor
    oracle  -- lowest true wealth (ceiling)

Metric: share of true poorest-quintile clusters MISSED at each budget
(lower is better). One curve per strategy per model.

Usage:
    python -m src.aid_allocation --preds outputs/metrics/uq_both_preds.parquet \
        --preds outputs/metrics/uq_homo_preds.parquet --names ours,homoscedastic
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config
from .utils import get_logger, save_json, set_seed

log = get_logger()

Z = float(norm.ppf(0.5 + config.COVERAGE_LEVEL / 2))


def miss_rate(order: np.ndarray, poor_mask: np.ndarray, k: int) -> float:
    funded = np.zeros(len(order), dtype=bool)
    funded[order[:k]] = True
    n_poor = poor_mask.sum()
    return float((poor_mask & ~funded).sum() / max(n_poor, 1))


def run(preds: pd.DataFrame, budgets: np.ndarray) -> pd.DataFrame:
    te = preds[preds["split"] == "test"].reset_index(drop=True)
    y = te["y_true"].values
    mu = te["y_pred"].values
    sd = np.sqrt(np.maximum(te["var_tot"].values, 1e-12))
    poor = y <= np.quantile(y, 0.2)
    rng = np.random.default_rng(config.SEED)

    orders = {
        "point": np.argsort(mu),
        "lcb": np.argsort(mu - Z * sd),
        "ucb": np.argsort(mu + Z * sd),
        "oracle": np.argsort(y),
        "random": rng.permutation(len(y)),
    }
    rows = []
    for frac in budgets:
        k = int(round(frac * len(y)))
        for strat, order in orders.items():
            rows.append({"budget_frac": frac, "strategy": strat,
                         "missed_poor_frac": miss_rate(order, poor, k)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", action="append", required=True,
                    help="predictions parquet (repeatable)")
    ap.add_argument("--names", default=None,
                    help="comma-separated display names, one per --preds")
    args = ap.parse_args()
    set_seed()
    names = (args.names.split(",") if args.names
             else [p.split("/")[-1].replace("_preds.parquet", "")
                   for p in args.preds])

    budgets = np.linspace(0.05, 0.4, 8)
    all_rows = []
    for path, name in zip(args.preds, names):
        df = run(pd.read_parquet(path), budgets)
        df["model"] = name
        all_rows.append(df)
    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(config.METRICS_DIR / "aid_allocation.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for (model, strat), g in out.groupby(["model", "strategy"]):
        if strat in ("ucb",):
            continue
        style = {"oracle": ":", "random": "--"}.get(strat, "-")
        lw = 1 if strat in ("oracle", "random") else 1.8
        label = (strat if strat in ("oracle", "random")
                 else f"{model} ({strat})")
        if strat in ("oracle", "random") and model != names[0]:
            continue
        ax.plot(g["budget_frac"], g["missed_poor_frac"], style, lw=lw,
                marker="o", ms=3, label=label)
    ax.set(xlabel="budget (fraction of clusters funded)",
           ylabel="poorest-quintile clusters missed",
           title="Aid targeting: point vs uncertainty-aware (LCB)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "aid_allocation.png", dpi=150)
    plt.close(fig)

    at20 = out[np.isclose(out["budget_frac"], 0.2)]
    save_json(at20.to_dict("records"),
              config.METRICS_DIR / "aid_allocation_at20.json")
    log.info("at 20%% budget:\n%s",
             at20.pivot_table(index="model", columns="strategy",
                              values="missed_poor_frac").to_string())


if __name__ == "__main__":
    main()
