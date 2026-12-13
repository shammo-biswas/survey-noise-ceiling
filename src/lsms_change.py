"""SustainBench LSMS change task (Task 1B) through the survey-noise model.

Labels-only: the within-stratum s^2 estimator of the paper, applied to the
benchmark's cluster-level CHANGE labels, which average household-level asset
changes over the n panel households of each cluster. Because the same
households are measured twice, s^2_Delta is the within-cluster variance of
household CHANGES (the cross-wave covariance is built in) and there is no
spatial mismatch: a change label's error is pure household sampling,
s^2_Delta / n_c.

Data: SustainBench release (Google Drive folder of the task page):
lsms_asset_diff_indices.csv -- 1,665 change labels, 1,287 clusters, 7,984
households, 5 countries, n_c per cluster (>= 3).

    python -m src.lsms_change            # labels-only: s^2, lambda_Delta, sampling share
    python -m src.lsms_change --r2       # + zero-shot change r^2 from our level models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .utils import get_logger

log = get_logger()
LSMS = config.RAW_DIR / "sustainbench_lsms" / "drive"
GADM = config.RAW_DIR / "gadm41"
NUM = config.PROJECT_ROOT / "camera_ready" / "numbers"
ISO = {"et": "ETH", "mw": "MWI", "ng": "NGA", "tz": "TZA", "ug": "UGA"}
LABELS = {"index_of_diff": "indexOfDiff (the benchmark's prediction target)",
          "diff_of_index": "diffOfIndex (secondary label)"}
B = 2000


def _ci(a, q=(2.5, 97.5), nd=3):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [round(float(x), nd) for x in np.percentile(a, q)]


def _admin1(df: pd.DataFrame) -> pd.Series:
    import geopandas as gpd
    out = pd.Series(index=df.index, dtype=object)
    for c, g in df.groupby("country"):
        poly = gpd.read_file(GADM / f"gadm41_{ISO[c]}_1.json")[["GID_1", "geometry"]]
        pts = gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(g.lon, g.lat), crs="EPSG:4326")
        j = gpd.sjoin(pts, poly, how="left", predicate="within")
        j = j[~j.index.duplicated()]
        miss = j.GID_1.isna()
        if miss.any():
            utm = pts.estimate_utm_crs()
            nn = gpd.sjoin_nearest(pts[miss.values].to_crs(utm), poly.to_crs(utm), how="left")
            j.loc[miss, "GID_1"] = nn[~nn.index.duplicated()].GID_1.values
        out.loc[g.index] = j.GID_1.values
    return out


def load_change() -> pd.DataFrame:
    p = pd.read_csv(LSMS / "lsms_asset_diff_indices.csv", dtype={"cluster_id": str})
    p["adm1"] = _admin1(p)
    p["pair"] = p["year.x"].astype(str) + "-" + p["year.y"].astype(str)
    p["stratum"] = p.country + "|" + p.pair + "|" + p.adm1.astype(str)
    p["ckey"] = p.country + "_" + p.cluster_id
    return p


def load_level() -> pd.DataFrame:
    p = pd.read_csv(LSMS / "lsms_asset_indices.csv", dtype={"cluster_id": str})
    p["adm1"] = _admin1(p)
    p["stratum"] = p.country + "|" + p.year.astype(str) + "|" + p.adm1.astype(str)
    p["ckey"] = p.country + "_" + p.cluster_id
    return p


def within_slope(d: pd.DataFrame, y: str) -> dict:
    """The paper's estimator: slope of demeaned (y - ybar_S)^2 on demeaned 1/n."""
    d = d.copy()
    g = d.groupby("stratum")
    d["x"] = 1.0 / d.n
    d["d2"] = (d[y] - g[y].transform("mean")) ** 2
    xw = d.x - g.x.transform("mean")
    dw = d.d2 - g.d2.transform("mean")
    sxx = float((xw ** 2).sum())
    s2 = float((xw * dw).sum() / sxx)
    resid = dw - s2 * xw
    dof = max(len(d) - d.stratum.nunique() - 1, 1)
    se = float(np.sqrt((resid ** 2).sum() / sxx / dof))
    return {"s2": s2, "se": se, "t": s2 / se, "sigma_b2": float((d.d2 - s2 * d.x).mean()),
            "n_used": int(len(d)), "strata": int(d.stratum.nunique())}


def _est_sample(d: pd.DataFrame, min_k: int) -> pd.DataFrame:
    return d[d.groupby("stratum").n.transform("size") >= min_k]


def analyse(d: pd.DataFrame, y: str, rng, min_k: int = 8) -> dict:
    est = _est_sample(d, min_k)
    fit = within_slope(est, y)
    s2 = max(fit["s2"], 0.0)
    v = float(d[y].var(ddof=0))
    samp = float((s2 / d.n).mean())
    lam = 1 - samp / v

    # cluster bootstrap: resample clusters (all their pairs together)
    keys = d.ckey.unique()
    pos = d.groupby("ckey").indices
    est_keys = set(est.index)
    bs = {"s2": [], "lambda": [], "sampling_share": []}
    for _ in range(B):
        take = rng.choice(keys, len(keys), replace=True)
        ix = np.concatenate([pos[k] for k in take])
        bd = d.iloc[ix]
        be = bd[bd.index.isin(est_keys)]
        try:
            s = max(within_slope(be, y)["s2"], 0.0)
        except ZeroDivisionError:
            continue
        sv = float((s / bd.n).mean())
        bs["s2"].append(s)
        bs["lambda"].append(1 - sv / float(bd[y].var(ddof=0)))
        bs["sampling_share"].append(100 * sv / float(bd[y].var(ddof=0)))

    per = {}
    for c, g in d.groupby("country"):
        gv = float(g[y].var(ddof=0))
        ge = _est_sample(g, min_k)
        own = within_slope(ge, y) if ge.stratum.nunique() >= 3 else None
        per[c] = {"pairs": int(len(g)), "median_n": float(g.n.median()),
                  "var_change": round(gv, 4),
                  "lambda_with_pooled_s2": round(1 - float((s2 / g.n).mean()) / gv, 3),
                  "sampling_share_pct_with_pooled_s2": round(100 * float((s2 / g.n).mean()) / gv, 1),
                  "own_s2": round(own["s2"], 3) if own else None,
                  "own_s2_t": round(own["t"], 2) if own else None}

    # country-specific s^2 (indexOfDiff is a separate PCA per country, so its
    # scale -- and hence s^2 -- differs by country); fall back to pooled when a
    # country's own slope is not estimable or not positive
    s2c = {c: (v["own_s2"] if v["own_s2"] is not None and v["own_s2"] > 0 else s2)
           for c, v in per.items()}
    sc = d.country.map(s2c) / d.n
    lam_c = 1 - float(sc.mean()) / v
    for c, g in d.groupby("country"):
        per[c]["lambda_with_own_s2"] = round(1 - float((s2c[c] / g.n).mean()) / float(g[y].var(ddof=0)), 3)
    country_specific = {"s2_by_country_used": {k: round(x, 3) for k, x in s2c.items()},
                        "lambda_change": round(lam_c, 3),
                        "sampling_share_pct": round(100 * (1 - lam_c), 1)}

    # sensitivity: minimum stratum size and stratum definition
    sens = {}
    for mk in (5, 8, 12):
        f = within_slope(_est_sample(d, mk), y)
        sens[f"min_stratum_{mk}"] = {"s2": round(f["s2"], 3), "t": round(f["t"], 2),
                                     "lambda": round(1 - float((max(f["s2"], 0) / d.n).mean()) / v, 3)}
    alt = d.assign(stratum=d.country + "|" + d.get("pair", d.get("year", "")).astype(str))
    f = within_slope(_est_sample(alt, min_k), y)
    sens["strata_without_admin1"] = {"s2": round(f["s2"], 3), "t": round(f["t"], 2),
                                     "lambda": round(1 - float((max(f["s2"], 0) / d.n).mean()) / v, 3)}

    dm = lambda c: est[c] - est.groupby("stratum")[c].transform("mean")
    d2 = (est[y] - est.groupby("stratum")[y].transform("mean")) ** 2
    xw = 1 / est.n - est.groupby("stratum").n.transform(lambda s: (1 / s).mean())
    wgt = (xw ** 2).groupby(est.country).sum()
    return {
        "label": LABELS.get(y, y),
        "s2_hat": round(fit["s2"], 4), "s2_se": round(fit["se"], 4), "s2_t": round(fit["t"], 2),
        "s2_ci95_cluster_bootstrap": _ci(bs["s2"], nd=4),
        "sigma_b2_real_between_cluster_within_stratum": round(fit["sigma_b2"], 4),
        "estimation_sample": {"pairs": fit["n_used"], "strata": fit["strata"], "min_stratum": min_k},
        "var_change_label": round(v, 4),
        "mean_sampling_variance": round(samp, 4),
        "lambda_change": round(lam, 3), "lambda_change_ci95": _ci(bs["lambda"]),
        "sampling_share_pct": round(100 * (1 - lam), 1),
        "sampling_share_ci95": _ci(bs["sampling_share"], nd=1),
        "real_change_share_pct": round(100 * lam, 1),
        "spatial_mismatch": 0.0,
        "with_country_specific_s2": country_specific,
        "sensitivity": sens,
        "per_country": per,
        "identification": {
            "corr_n_demeaned_label_within_strata": round(float(np.corrcoef(dm("n"), dm(y))[0, 1]), 3),
            "corr_n_squared_deviation_within_strata": round(float(np.corrcoef(
                dm("n"), d2 - d2.groupby(est.stratum).transform("mean"))[0, 1]), 3),
            "within_stratum_share_of_var_1_over_n": round(float(
                (xw ** 2).sum() / ((1 / est.n - (1 / est.n).mean()) ** 2).sum()), 3),
            "identifying_weight_by_country": (wgt / wgt.sum()).round(3).to_dict()},
        "B": B}


def labels_only() -> dict:
    rng = np.random.default_rng(config.SEED)
    d = load_change()
    res = {"dataset": ("SustainBench Task 1B (change in poverty over time), LSMS-ISA panels: "
                       "Ethiopia 2011-15, Malawi 2010-16, Nigeria 2010-15, Tanzania 2008-12, "
                       "Uganda 2005-09-13; file lsms_asset_diff_indices.csv from the benchmark's "
                       "Google Drive release"),
           "counts": {"change_labels": int(len(d)), "clusters": int(d.ckey.nunique()),
                      "households": int(d.groupby("ckey").n.max().sum()),
                      "countries": int(d.country.nunique()),
                      "n_range": [int(d.n.min()), int(d.n.max())], "median_n": float(d.n.median())},
           "strata": "country x survey pair x GADM 4.1 admin-1 (>= 8 labels), the LSMS analogue of the DHS strata",
           "estimator": ("identical to the paper: within-stratum slope of the squared deviation on 1/n_c. "
                         "lambda_Delta = 1 - mean(s2/n_c) / Var(change label) over all 1,665 labels. "
                         "Same households in both rounds => no spatial mismatch; the sampling term "
                         "already contains the cross-wave covariance.")}
    for y in LABELS:
        res[y] = analyse(d, y, rng)
        log.info("[%s] s2=%.3f (t=%.1f)  lambda=%.3f  sampling share=%.1f%%", y,
                 res[y]["s2_hat"], res[y]["s2_t"], res[y]["lambda_change"],
                 res[y]["sampling_share_pct"])
    lv = load_level()
    lv = lv.rename(columns={"asset_index": "level"})
    res["level_for_reference"] = analyse(lv, "level", rng)
    res["level_for_reference"]["label"] = ("round-level asset index of the same panel households "
                                           "(lsms_asset_indices.csv)")
    return res


# --------------------------------------------------------------------------- #
# bonus: zero-shot change r^2 from our DHS-trained level models
# --------------------------------------------------------------------------- #
def change_r2(res: dict) -> dict:
    """Difference of predicted levels (DHS-trained, no LSMS training) vs the
    change labels; r^2 pooled, per country, and against lambda_Delta."""
    pred = pd.read_parquet(config.METRICS_DIR / "lsms_level_preds.parquet")
    d = load_change()
    out = {"protocol": ("zero-shot: level models trained on DHS (SustainBench split) predict each "
                        "LSMS cluster-year from its image; predicted change = difference of the two "
                        "predicted levels. No LSMS label is used for training or calibration; "
                        "r^2 = squared Pearson correlation over all 1,665 labels.")}
    rng = np.random.default_rng(config.SEED)
    for src in sorted(pred.source.unique()):
        p = pred[pred.source == src].set_index("lsms_id").y_pred
        d["dp"] = p.reindex(d["lsms_id.y"]).values - p.reindex(d["lsms_id.x"]).values
        ok = d.dp.notna()
        blk = {"n_labels_with_both_images": int(ok.sum())}
        keys = d[ok].ckey.unique()
        pos = d[ok].reset_index(drop=True).groupby("ckey").indices
        dd = d[ok].reset_index(drop=True)
        for y in LABELS:
            r2 = float(np.corrcoef(dd[y], dd.dp)[0, 1] ** 2)
            bs = []
            for _ in range(B):
                ix = np.concatenate([pos[k] for k in rng.choice(keys, len(keys), replace=True)])
                bs.append(np.corrcoef(dd[y].values[ix], dd.dp.values[ix])[0, 1] ** 2)
            lam = res[y]["lambda_change"]
            blk[y] = {"r2": round(r2, 4), "r2_ci95_cluster_bootstrap": _ci(bs, nd=4),
                      "lambda_change": lam, "r2_corrected": round(r2 / lam, 4),
                      "per_country_r2": {c: round(float(np.corrcoef(g[y], g.dp)[0, 1] ** 2), 4)
                                         for c, g in dd.groupby("country")}}
        out[src] = blk
    return out


def level_r2() -> dict:
    """Zero-shot LEVEL r^2: DHS-trained models vs the LSMS cluster asset index
    (2,763 cluster-years), with a cluster bootstrap over LSMS clusters."""
    pred = pd.read_parquet(config.METRICS_DIR / "lsms_level_preds.parquet")
    lv = load_level()
    out = {"protocol": ("zero-shot: each DHS-trained level model predicts every LSMS cluster-year from its "
                        "image; r^2 = squared Pearson correlation with the LSMS asset index "
                        "(lsms_asset_indices.csv), no LSMS label used for training or calibration. "
                        f"CI: bootstrap over LSMS clusters (B={B}).")}
    rng = np.random.default_rng(config.SEED)
    for src in sorted(pred.source.unique()):
        d = lv.merge(pred[pred.source == src][["lsms_id", "y_pred"]], on="lsms_id", how="inner").reset_index(drop=True)
        pos = d.groupby("ckey").indices
        keys = list(pos)
        r2 = float(np.corrcoef(d.asset_index, d.y_pred)[0, 1] ** 2)
        bs = []
        for _ in range(B):
            ix = np.concatenate([pos[k] for k in rng.choice(keys, len(keys), replace=True)])
            bs.append(np.corrcoef(d.asset_index.values[ix], d.y_pred.values[ix])[0, 1] ** 2)
        out[src] = {"n_cluster_years": int(len(d)), "n_clusters": int(len(keys)), "r2": round(r2, 4),
                    "r2_ci95_cluster_bootstrap": _ci(bs, nd=3),
                    "per_country_r2": {c: round(float(np.corrcoef(g.asset_index, g.y_pred)[0, 1] ** 2), 3)
                                       for c, g in d.groupby("country")}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", action="store_true")
    args = ap.parse_args()
    res = labels_only()
    if args.r2:
        res["zero_shot_level_r2"] = level_r2()
        res["bonus_change_r2"] = change_r2(res)
    path = NUM / "cr5_sustainbench_lsms_change.json"
    path.write_text(json.dumps({"generated_by": "python -m src.lsms_change" + (" --r2" if args.r2 else ""),
                                **res}, indent=2, default=float))
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
