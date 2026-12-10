"""
Combine seed runs into a deep ensemble (baseline 8) -- prediction-level, no GPU.

Reads outputs/metrics/<prefix>_s{seed}_preds.parquet for each seed (plus the
default-seed run <prefix>_preds.parquet if present), then:
    mu_ens   = mean_k mu_k
    var_tot  = mean_k var_tot_k + Var_k(mu_k)     (law of total variance)
var_a is common across members (survey design), so the epistemic spread lands
in var_e.

Usage (after training 5 seeds of a variant):
    python -m src.ensembles --prefix uq_both --seeds 42,1,2,3,4
    python -m src.ensembles --prefix uq_homo --seeds 42,1,2,3,4   # classic DE
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .evaluate import evaluate_predictions
from .uq_metrics import evaluate_uq_predictions
from .utils import get_logger

log = get_logger()


def member_path(prefix: str, seed: int) -> str:
    suffix = "" if seed == config.SEED else f"_s{seed}"
    return str(config.METRICS_DIR / f"{prefix}{suffix}_preds.parquet")


def combine(prefix: str, seeds: list[int]) -> pd.DataFrame:
    members = []
    for s in seeds:
        p = member_path(prefix, s)
        try:
            members.append(pd.read_parquet(p))
        except FileNotFoundError:
            log.warning("missing member %s (skipped)", p)
    if len(members) < 2:
        raise SystemExit("need >= 2 members for an ensemble")
    log.info("combining %d members", len(members))

    base = members[0].sort_values("DHSID_EA").reset_index(drop=True)
    mus, vars_ = [], []
    for m in members:
        m = m.set_index("DHSID_EA").loc[base["DHSID_EA"]]
        mus.append(m["y_pred"].values)
        vars_.append(m["var_tot"].values)
    mus = np.stack(mus)
    vars_ = np.stack(vars_)

    out = base.copy()
    out["y_pred"] = mus.mean(0)
    epi = mus.var(0)
    var_a = out["var_a"].values if "var_a" in out else np.zeros(len(out))
    out["var_a"] = var_a
    out["var_e"] = np.clip(vars_.mean(0) - var_a, 0, None) + epi
    out["var_tot"] = out["var_a"] + out["var_e"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="e.g. uq_both / uq_homo")
    ap.add_argument("--seeds", default="42,1,2,3,4")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = combine(args.prefix, seeds)
    name = f"ensemble_{args.prefix}"
    evaluate_predictions(out[["DHSID_EA", "cname", "split",
                              "y_true", "y_pred"]].copy(), name)
    evaluate_uq_predictions(out, name)


if __name__ == "__main__":
    main()
