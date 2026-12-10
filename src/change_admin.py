"""
District-level (admin1) change task -- the corrected centerpiece.

The cluster-level Delta task fails (r^2 ~ 0) because dy between two jittered,
distinct locations is swamped by spatial-mismatch + doubled sampling noise. The
noise model predicts the cure: aggregate clusters to a district, and the
aleatoric variance of the district mean falls to
    var_a(district) = sum_i (n_i / N)^2 * s_i^2 / n_i = sum_i n_i s_i^2 / N^2
(N = pooled households), so the survey-noise floor drops ~ (#clusters)x and the
real change signal emerges. This module works entirely from a trained LEVEL
model's per-cluster predictions -- no GPU, seconds to run.

Pipeline:
  1. aggregate per-cluster (y_true, y_pred, n, s^2) to (country, admin1, year):
     n-weighted district means + exact aggregated var_a(district).
  2. form district-year pairs (>= PAIR_MIN_YEAR_GAP apart); time & country splits.
  3. change predictors of  d_ytrue = ytrue(t2) - ytrue(t1):
       difflevels : d_ypred = ypred(t2) - ypred(t1)          (naive)
       ridge      : linear de-bias  d_ytrue ~ [d_ypred, levels, n]  (learned)
  4. UQ: var_tot = var_a(dchange) + var_e   (var_e = residual, homoscedastic)
  5. ceiling lambda, attenuation-corrected r^2, and the gap decomposition vs the
     level task -- written for paper_tables + a figure.

Usage:
    python -m src.change_admin --level-preds outputs/metrics/uq_both_preds.parquet
    python -m src.change_admin --unit adm1 --min-clusters 5
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from . import config
from .evaluate import evaluate_predictions, regression_metrics
from .noise_model import gap_decomposition, reliability
from .uq_metrics import evaluate_uq_predictions
from .utils import get_logger, load_json, save_json

log = get_logger()


def _s2_by_urban():
    est = config.OUTPUT_DIR / "s2_estimates.json"
    if est.exists():
        e = load_json(est)
        return e["s2_global"], e.get("groups", {})
    log.warning("no s2_estimates.json; using S2_PRIOR")
    return config.S2_PRIOR, {}


def attach_true_var_a(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute per-cluster survey variance from n_hh + s^2(urban), so the
    source model may be homoscedastic (which stores var_a=0)."""
    s2g, groups = _s2_by_urban()
    df = df.copy()
    urb = df["urban"].astype(str).str.upper().str[0]
    df["s2"] = urb.map(lambda u: groups.get(u, s2g)).astype(float)
    df["n_hh"] = df["n_hh"].clip(lower=1.0)
    df["var_a_true"] = df["s2"] / df["n_hh"]
    return df


def aggregate_units(level_preds: pd.DataFrame, unit_cols: list[str],
                    min_clusters: int) -> pd.DataFrame:
    """Per-cluster level predictions -> district-year rows with exact var_a."""
    df = attach_true_var_a(level_preds)

    rows = []
    for key, g in df.groupby(unit_cols + ["year"]):
        if len(g) < min_clusters:
            continue
        n = g["n_hh"].values
        N = n.sum()
        # aleatoric variance of the n-weighted district mean
        var_a_unit = float(np.sum(n * g["s2"].values) / N ** 2)
        rec = dict(zip(unit_cols + ["year"], key if isinstance(key, tuple)
                       else (key,)))
        rec.update({
            "yt": float(np.average(g["y_true"], weights=n)),
            "yp": float(np.average(g["y_pred"], weights=n)),
            "N": float(N), "n_clusters": int(len(g)),
            "var_a_unit": var_a_unit, "split": g["split"].iloc[0],
        })
        rows.append(rec)
    units = pd.DataFrame(rows)
    log.info("aggregated to %d %s-year units (median %d clusters/unit)",
             len(units), "+".join(unit_cols),
             int(units["n_clusters"].median()) if len(units) else 0)
    return units


def make_pairs(units: pd.DataFrame, unit_cols: list[str],
               split_by: str) -> pd.DataFrame:
    rows = []
    for _, u in units.groupby(unit_cols):
        a = u.sort_values("year").to_dict("records")
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if a[j]["year"] - a[i]["year"] < config.PAIR_MIN_YEAR_GAP:
                    continue
                r = {c: a[i][c] for c in unit_cols}
                r.update({
                    "year1": a[i]["year"], "year2": a[j]["year"],
                    "d_ytrue": a[j]["yt"] - a[i]["yt"],
                    "d_ypred": a[j]["yp"] - a[i]["yp"],
                    "yp1": a[i]["yp"], "yp2": a[j]["yp"],
                    "N1": a[i]["N"], "N2": a[j]["N"],
                    "var_a": a[i]["var_a_unit"] + a[j]["var_a_unit"],
                    "split_country": a[i]["split"],
                })
                rows.append(r)
    pairs = pd.DataFrame(rows)
    y2 = pairs["year2"]
    pairs["split_time"] = np.where(y2 <= 2012, "train",
                          np.where(y2 <= config.DELTA_TRAIN_MAX_YEAR, "val",
                                   "test"))
    pairs["split"] = pairs[f"split_{split_by}"]
    pairs["cname"] = pairs["cname"] if "cname" in pairs else "NA"
    log.info("district pairs: %d  (split: %s)", len(pairs),
             pairs["split"].value_counts().to_dict())
    return pairs


def _uq_frame(pairs, y_pred, var_e, name):
    out = pairs.copy()
    out["y_true"] = out["d_ytrue"]
    out["y_pred"] = y_pred
    out["var_a"] = out["var_a"]
    out["var_e"] = var_e
    out["var_tot"] = out["var_a"] + out["var_e"]
    out["DHSID_EA"] = (out["cname"].astype(str) + "_" + out.get(
        "adm1dhs", pd.Series(range(len(out)))).astype(str) + "_"
        + out["year1"].astype(str) + "_" + out["year2"].astype(str))
    return out


def run_predictor(pairs: pd.DataFrame, kind: str, tag: str = "") -> pd.DataFrame:
    tr = pairs[pairs["split"] == "train"]
    if kind == "difflevels":
        yhat = pairs["d_ypred"].values
        resid = tr["d_ytrue"].values - tr["d_ypred"].values
    else:  # ridge de-bias
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        feats = ["d_ypred", "yp1", "yp2", "N1", "N2"]
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        if len(tr) < 20:
            log.warning("only %d train pairs for ridge; using difflevels", len(tr))
            return run_predictor(pairs, "difflevels", tag)
        m.fit(tr[feats].values, tr["d_ytrue"].values)
        yhat = m.predict(pairs[feats].values)
        resid = tr["d_ytrue"].values - m.predict(tr[feats].values)
    var_e = float(np.var(resid))
    name = f"delta_admin{tag}_{kind}"
    out = _uq_frame(pairs, yhat, var_e, name)
    te = out[out["split"] == "test"]
    r2 = regression_metrics(te["y_true"], te["y_pred"])["r2_pearson"]
    log.info("[%s] test change r2=%.3f (n=%d)", name, r2, len(te))
    evaluate_predictions(out[["DHSID_EA", "cname", "split",
                              "y_true", "y_pred"]].copy(), name,
                         "delta_" + config.TARGET)
    evaluate_uq_predictions(out, name)
    return out


def decomposition(level_preds: pd.DataFrame, change_out: pd.DataFrame) -> None:
    lp = attach_true_var_a(level_preds)
    lt = lp[lp["split"] == "test"]
    r2_lvl = regression_metrics(lt["y_true"], lt["y_pred"])["r2_pearson"]
    lam_lvl = reliability(lt["y_true"].values, lt["var_a_true"].values)
    ct = change_out[change_out["split"] == "test"]
    r2_dy = regression_metrics(ct["y_true"], ct["y_pred"])["r2_pearson"]
    lam_dy = reliability(ct["y_true"].values, ct["var_a"].values)
    dec = gap_decomposition(r2_lvl, lam_lvl, r2_dy, lam_dy)
    save_json({"scale": "admin1", "level": {"r2": r2_lvl, "lambda": lam_lvl},
               "change": {"r2": r2_dy, "lambda": lam_dy,
                          "r2_corrected": dec["r2_corrected_change"]},
               "decomposition": dec},
              config.METRICS_DIR / "gap_decomposition_admin.json")
    log.info("DISTRICT gap: level r2=%.3f (ceil %.3f) | change r2=%.3f "
             "(ceil %.3f, corrected %.3f)", r2_lvl, lam_lvl, r2_dy, lam_dy,
             dec["r2_corrected_change"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.scatter(ct["y_true"], ct["y_pred"], s=10, alpha=0.4, edgecolors="none")
    lo = float(min(ct["y_true"].min(), ct["y_pred"].min()))
    hi = float(max(ct["y_true"].max(), ct["y_pred"].max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set(xlabel="true district asset change", ylabel="predicted change",
           title=f"District-level change (test)\nr²={r2_dy:.3f}  "
                 f"ceiling={lam_dy:.3f}  corrected={dec['r2_corrected_change']:.3f}")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "change_admin_scatter.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="District-level change task")
    ap.add_argument("--level-preds",
                    default=str(config.METRICS_DIR / "uq_both_preds.parquet"),
                    help="per-cluster level predictions (needs var_a, n_hh)")
    ap.add_argument("--unit", default="adm1", choices=["adm1", "country"])
    ap.add_argument("--min-clusters", type=int, default=5)
    ap.add_argument("--split-by", default="time", choices=["time", "country"])
    ap.add_argument("--source-tag", default=None,
                    help="tag appended to output names (e.g. 'resnet', 'sanef') "
                         "so district files from different level models never "
                         "overwrite each other; omit for the untagged default")
    ap.add_argument("--countries", default="heldout",
                    choices=["heldout", "test", "all"],
                    help="which clusters may form districts: 'heldout' "
                         "(val+test countries; DEFAULT -- no district contains "
                         "any training cluster, the paper protocol), 'test' "
                         "(strictest, fewer pairs), 'all' (includes in-sample "
                         "train-country districts; diagnostics only)")
    args = ap.parse_args()

    preds = pd.read_parquet(args.level_preds)
    if args.countries == "heldout":
        preds = preds[preds["split"].isin(["val", "test"])]
    elif args.countries == "test":
        preds = preds[preds["split"] == "test"]
    log.info("district clusters restricted to '%s' countries: %d clusters",
             args.countries, len(preds))
    if "adm1dhs" not in preds.columns:
        idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "adm1dhs"]]
        preds = preds.merge(idx, on="DHSID_EA", how="left")
    for c in ("var_a", "n_hh", "urban", "year", "split", "cname"):
        if c not in preds.columns:
            raise SystemExit(f"level preds missing '{c}' -- use a uq_* preds file")

    unit_cols = ["cname", "adm1dhs"] if args.unit == "adm1" else ["cname"]
    units = aggregate_units(preds, unit_cols, args.min_clusters)
    pairs = make_pairs(units, unit_cols, args.split_by)
    if (pairs["split"] == "test").sum() < 30:
        raise SystemExit("too few district test pairs; lower --min-clusters")

    tag = f"_{args.source_tag}" if args.source_tag else ""
    diff = run_predictor(pairs, "difflevels", tag)
    run_predictor(pairs, "ridge", tag)
    decomposition(preds, diff)


if __name__ == "__main__":
    main()
