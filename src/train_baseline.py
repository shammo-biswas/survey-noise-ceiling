"""
Step 4 -- classical ("regular") model benchmark on handcrafted features.

Trains several standard regressors on the 75-dim summary-statistic features and
evaluates each with the SustainBench protocol (train on train countries, select
on val, report on test). These are strong, fast, CPU-only baselines and are the
natural reference point before any deep model.

Models:
    mean        -- predict the train-set mean (trivial floor; r2 ~ 0)
    nl_ridge    -- Ridge on nightlights features ONLY (classic poverty proxy)
    ridge       -- Ridge on all features (standardised)
    rf          -- RandomForest
    hgb         -- HistGradientBoosting   (or XGBoost/LightGBM if installed)

Usage:
    python -m src.train_baseline
    python -m src.train_baseline --models ridge,hgb
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluate import evaluate_predictions
from .features import feature_names
from .utils import get_logger, set_seed

log = get_logger()


def load_xy(target: str):
    index = pd.read_parquet(config.INDEX_PARQUET)
    feats = pd.read_parquet(config.FEATURES_PARQUET)
    df = index.merge(feats, on="DHSID_EA", how="inner")
    log.info("merged index+features: %d clusters", len(df))
    cols = feature_names()
    nl_cols = [c for c in cols if c.startswith("NIGHTLIGHTS") or c.startswith("NL_")]
    splits = {s: df[df["split"] == s] for s in ["train", "val", "test"]}
    for s, g in splits.items():
        log.info("  %-5s: %d clusters", s, len(g))
    return df, cols, nl_cols, splits, target


def _build_model(name: str):
    if name == "mean":
        return None
    if name == "nl_ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                     max_depth=None, random_state=config.SEED)
    if name == "hgb":
        try:
            from xgboost import XGBRegressor
            return XGBRegressor(n_estimators=600, learning_rate=0.05,
                                max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                n_jobs=-1, random_state=config.SEED)
        except ImportError:
            return HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.05, max_depth=None,
                l2_regularization=1.0, random_state=config.SEED)
    raise ValueError(f"unknown model '{name}'")


def _predict_split(model, X):
    return model.predict(X)


def run_model(name: str, df, cols, nl_cols, splits, target) -> dict:
    set_seed()
    use_cols = nl_cols if name == "nl_ridge" else cols
    tr = splits["train"]
    Xtr, ytr = tr[use_cols].values, tr[target].values

    model = _build_model(name)
    if model is not None:
        log.info("fitting '%s' on %d train clusters (%d features)",
                 name, len(Xtr), len(use_cols))
        model.fit(Xtr, ytr)

    parts = []
    for s, g in splits.items():
        if len(g) == 0:
            continue
        if model is None:                      # mean baseline
            pred = np.full(len(g), ytr.mean())
        else:
            pred = _predict_split(model, g[use_cols].values)
        parts.append(pd.DataFrame({
            "DHSID_EA": g["DHSID_EA"].values,
            "cname": g["cname"].values,
            "split": s,
            "y_true": g[target].values,
            "y_pred": pred,
        }))
    preds = pd.concat(parts, ignore_index=True)
    return evaluate_predictions(preds, f"baseline_{name}", target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Classical baselines")
    ap.add_argument("--models", default="mean,nl_ridge,ridge,rf,hgb")
    ap.add_argument("--target", default=config.TARGET)
    args = ap.parse_args()

    df, cols, nl_cols, splits, target = load_xy(args.target)
    summary = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        rep = run_model(name, df, cols, nl_cols, splits, target)
        row = {"model": name}
        for s in ["val", "test"]:
            if s in rep["splits"]:
                row[f"{s}_r2"] = round(rep["splits"][s]["r2_pearson"], 4)
                row[f"{s}_rmse"] = round(rep["splits"][s]["rmse"], 4)
        summary.append(row)

    table = pd.DataFrame(summary)
    table.to_csv(config.METRICS_DIR / "baseline_summary.csv", index=False)
    log.info("\n===== BASELINE SUMMARY (target=%s) =====\n%s",
             target, table.to_string(index=False))


if __name__ == "__main__":
    main()
