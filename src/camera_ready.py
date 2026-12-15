"""Supplementary analyses of the camera-ready paper.

One function per item. Each writes ONE pinned file to camera_ready/numbers/.
No model is retrained: everything is computed from the shipped
predictions, the public labels and the LSMS microdata.

    python -m src.camera_ready                 # all items
    python -m src.camera_ready --items cr1 cr3 # a subset

Items
    cr1  paired fusion-vs-Fay-Herriot test, country-clustered bootstrap
    cr2  within-stratum sample-size diagnostics (n vs wealth, s^2 with controls)
    cr3  district change on time-stable GADM admin-1 units
    cr4  Nigeria GHS-Panel with full EA keys and cross-wave covariance
    cr6  pseudo-panel change-variance split (sampling / mismatch / real)
    cr7  Fig. 2 tile values (+ replacement candidates for panel c)
    cr8  country-clustered CIs for cluster-change r^2 and lambda
(cr5, the SustainBench LSMS change task, lives in src/lsms_change.py.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .change_admin import attach_true_var_a
from .eb_fusion import fuse_level
from .fh_baseline import build_fh
from .noise_model import attach_n, fit_s2_within_strata
from .utils import get_logger, load_json

log = get_logger()
MET = config.METRICS_DIR
OUT = config.OUTPUT_DIR
NUM = config.PROJECT_ROOT / "camera_ready" / "numbers"
NUM.mkdir(parents=True, exist_ok=True)
GADM_DIR = config.RAW_DIR / "gadm41"

B = 3000
RESNET, SANEF = "uq_both_2stage", "hybridsane_both_flag_2stage"
SRC_LABEL = {RESNET: "ResNet SANE (flagship of the submitted Table 3)",
             SANEF: "SANE-F (DINOv3-SAT + spectral CNN)"}

ISO3 = {"AM": "ARM", "AO": "AGO", "BU": "BDI", "CI": "CIV", "EG": "EGY",
        "ET": "ETH", "KH": "KHM", "KY": "KGZ", "ML": "MLI", "NP": "NPL",
        "PK": "PAK", "RW": "RWA", "SZ": "SWZ", "BF": "BFA", "BJ": "BEN",
        "BO": "BOL", "CO": "COL", "DR": "DOM", "GA": "GAB", "GN": "GIN",
        "GY": "GUY", "HT": "HTI", "NM": "NAM", "SL": "SLE", "TD": "TCD",
        "TZ": "TZA",
        # time-split change pairs also cover these (Table 3 change fusion)
        "BD": "BGD", "CM": "CMR", "GH": "GHA", "KE": "KEN", "LB": "LBR", "MD": "MDG",
        "MW": "MWI", "MZ": "MOZ", "NG": "NGA", "PH": "PHL", "SN": "SEN", "TG": "TGO",
        "TJ": "TJK", "UG": "UGA", "ZM": "ZMB", "ZW": "ZWE"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1] ** 2)


def _ci(a, q=(2.5, 97.5), nd=3):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [round(float(x), nd) for x in np.percentile(a, q)]


def _held(c: str) -> bool:
    return config.COUNTRY_TO_SPLIT.get(c, "none") in ("val", "test")


def _write(name: str, obj: dict) -> None:
    path = NUM / f"{name}.json"
    obj = {"generated_by": f"python -m src.camera_ready --items {name.split('_')[0]}",
           **obj}
    path.write_text(json.dumps(obj, indent=2, default=float))
    log.info("wrote %s", path)


def _s2_groups() -> tuple[float, dict]:
    e = load_json(OUT / "s2_estimates.json")
    return e["s2_global"], e.get("groups", {})


def _disp() -> dict:
    j = pd.read_csv(MET / "robust_jitter.csv").set_index("group")["sigma_disp2_bound"]
    return {"U": float(j["urban"]), "R": float(j["rural"])}


# --------------------------------------------------------------------------- #
# cr1  fusion vs Fay-Herriot, paired, country-clustered
# --------------------------------------------------------------------------- #
def cr1() -> None:
    rng = np.random.default_rng(config.SEED)
    pairs = pd.read_parquet(OUT / "pairs_repeated.parquet")
    tgt = pairs.y2.values
    lab = pd.read_csv(config.LABELS_CSV)
    fh = build_fh(attach_n(lab[lab[config.TARGET].notna()].copy())).set_index("DHSID_EA")
    j = fh.reindex(pairs.DHSID_EA1.values)
    se = {"raw": (j[config.TARGET].values - tgt) ** 2,
          "fh": (j.y_fh.values - tgt) ** 2}
    for src in (RESNET, SANEF):
        f = fuse_level(pd.read_parquet(MET / f"{src}_preds.parquet"), src, "auto")
        se[src] = (f.set_index("DHSID_EA").y_fused.reindex(pairs.DHSID_EA1.values).values
                   - tgt) ** 2
    assert all(np.isfinite(v).all() for v in se.values()), "missing estimator on a pair"

    shipped = {s: load_json(MET / f"fusion_{s}_level_metrics.json")["revisit"]
               for s in (RESNET, SANEF)}
    fhj = load_json(MET / "fh_baseline.json")
    cs = pairs.cname.values
    res = {"protocol": ("Revisit pairs (pairs_repeated.parquet; 2 km urban / 5 km rural, "
                        ">=3-year gap). Each round-one estimator is scored against the "
                        "independent round-two survey label. Statistic = (MSE_FH - "
                        "MSE_fused) / MSE_raw x 100, i.e. the extra MSE reduction from "
                        "the satellite prior beyond Fay-Herriot, in points of raw MSE. "
                        "Country-clustered paired bootstrap: countries resampled with "
                        "replacement, the same draw applied to all estimators."),
           "B": B, "seed": config.SEED}
    for name, m in (("all_pairs", np.ones(len(pairs), bool)),
                    ("held_out_countries", pairs.cname.map(_held).values)):
        ctry = np.unique(cs[m])
        sums = {k: pd.Series(v[m]).groupby(cs[m]).sum().reindex(ctry).values
                for k, v in se.items()}
        cnt = pd.Series(np.ones(m.sum())).groupby(cs[m]).sum().reindex(ctry).values
        draws = rng.integers(0, len(ctry), (B, len(ctry)))
        tot = {k: v[draws].sum(1) for k, v in sums.items()}
        block = {"n_pairs": int(m.sum()), "n_countries": int(len(ctry)),
                 "mse": {k: round(float(v.sum() / cnt.sum()), 4) for k, v in sums.items()
                         if k in ("raw", "fh")},
                 "fh_gain_vs_raw_pct": round(100 * (1 - sums["fh"].sum() / sums["raw"].sum()), 2),
                 "fh_gain_vs_raw_ci95": _ci(100 * (1 - tot["fh"] / tot["raw"]), nd=2)}
        for src in (RESNET, SANEF):
            point = 100 * (sums["fh"].sum() - sums[src].sum()) / sums["raw"].sum()
            bs = 100 * (tot["fh"] - tot[src]) / tot["raw"]
            block[src] = {
                "label": SRC_LABEL[src],
                "mse_fused": round(float(sums[src].sum() / cnt.sum()), 4),
                "fused_gain_vs_raw_pct": round(100 * (1 - sums[src].sum() / sums["raw"].sum()), 2),
                "fused_gain_vs_raw_ci95": _ci(100 * (1 - tot[src] / tot["raw"]), nd=2),
                "increment_over_FH_pts_of_raw_mse": round(float(point), 2),
                "increment_ci95": _ci(bs, nd=2),
                "P_increment_gt_0": round(float(np.mean(bs > 0)), 4)}
        res[name] = block
    res["consistency_with_submission"] = {
        "fh_file": {"n_pairs": fhj["n_pairs"], "mse_raw": round(fhj["mse"]["raw"], 4),
                    "mse_fh": round(fhj["mse"]["fh"], 4), "gain_pct": fhj["gain_vs_raw_pct"]},
        **{f"fusion_file_{s}": {"n_pairs": shipped[s]["n_pairs"],
                                "mse_fused": round(shipped[s]["mse"]["fused"], 4),
                                "gain_pct": round(100 * shipped[s]["gain_vs_raw_fused"], 2)}
           for s in (RESNET, SANEF)}}
    _write("cr1_fusion_vs_fh_paired", res)


# --------------------------------------------------------------------------- #
# cr2  sample-size diagnostics within strata
# --------------------------------------------------------------------------- #
def _strata(df: pd.DataFrame, min_k: int = 8) -> pd.DataFrame:
    d = df.copy()
    d["U"] = d.urban.astype(str).str.upper().str[0]
    d["stratum"] = (d.cname + "|" + d.U + "|" + d.year.astype(str) + "|"
                    + d.adm1dhs.astype(str))
    return d[d.groupby("stratum").asset_index.transform("size") >= min_k].copy()


def _slope(d: pd.DataFrame, by: str = "stratum", controls=()) -> float:
    d = d.copy()
    d["x"] = 1 / d.n_asset
    d["d2"] = (d.asset_index - d.groupby(by).asset_index.transform("mean")) ** 2
    cols = ["x", "d2", *controls]
    w = d[cols] - d.groupby(by)[cols].transform("mean")
    beta = np.linalg.lstsq(w[["x", *controls]].values, w["d2"].values, rcond=None)[0]
    return float(beta[0])


def cr2() -> None:
    rng = np.random.default_rng(config.SEED)
    idx = pd.read_parquet(config.INDEX_PARQUET)
    allc = idx[idx.asset_index.notna() & idx.n_asset.notna()].copy()
    d = _strata(allc)
    g = d.groupby("stratum")
    dm = lambda c: d[c] - g[c].transform("mean")
    d["dev"] = dm("asset_index")
    d["d2"] = d.dev ** 2
    d["inv_n"] = 1 / d.n_asset

    # (a) pooled within-stratum correlations
    corr = {
        "corr_n_demeaned_wealth": round(float(np.corrcoef(dm("n_asset"), d.dev)[0, 1]), 4),
        "corr_n_squared_deviation": round(float(np.corrcoef(dm("n_asset"), dm("d2"))[0, 1]), 4),
        "corr_inv_n_squared_deviation": round(float(np.corrcoef(dm("inv_n"), dm("d2"))[0, 1]), 4),
        "note": ("pooled within-stratum (fixed-effects) correlations. The noise model PREDICTS "
                 "corr(n, d^2) < 0 (smaller samples scatter more): that association is the "
                 "identifying signal for s^2, not a confounder. A confounder would show up as "
                 "corr(n, demeaned wealth) != 0."),
    }
    for u in ("U", "R"):
        h = d[d.U == u]
        hm = lambda c: h[c] - h.groupby("stratum")[c].transform("mean")
        corr[f"corr_n_demeaned_wealth_{u}"] = round(float(np.corrcoef(hm("n_asset"), hm("asset_index"))[0, 1]), 4)
        corr[f"corr_n_squared_deviation_{u}"] = round(float(np.corrcoef(hm("n_asset"), hm("d2"))[0, 1]), 4)

    # (b) stratum-by-stratum correlations
    per = []
    for k, s in g:
        if s.n_asset.nunique() < 2 or len(s) < 8:
            continue
        per.append({"k": len(s), "r_wealth": np.corrcoef(s.n_asset, s.asset_index)[0, 1],
                    "r_d2": np.corrcoef(s.n_asset, (s.asset_index - s.asset_index.mean()) ** 2)[0, 1]})
    per = pd.DataFrame(per).dropna()
    # null spread: shuffle n within strata
    null = []
    for _ in range(200):
        nn = d.groupby("stratum").n_asset.transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).values)
        rr = []
        for k, s in d.assign(nn=nn).groupby("stratum"):
            if s.nn.nunique() > 1 and len(s) >= 8:
                rr.append(np.corrcoef(s.nn, s.asset_index)[0, 1])
        null.append(np.nanmedian(rr))
        if len(null) >= 50:
            break
    per_stratum = {
        "n_strata_with_n_variation": int(len(per)),
        "corr_n_wealth": {"median": round(float(per.r_wealth.median()), 4),
                          "iqr": _ci(per.r_wealth, (25, 75), 3),
                          "mean": round(float(per.r_wealth.mean()), 4),
                          "share_negative": round(float((per.r_wealth < 0).mean()), 3),
                          "null_median_if_n_shuffled_within_strata_ci95": _ci(null, nd=4)},
        "corr_n_squared_deviation": {"median": round(float(per.r_d2.median()), 4),
                                     "iqr": _ci(per.r_d2, (25, 75), 3),
                                     "share_negative": round(float((per.r_d2 < 0).mean()), 3)}}

    # (c) s^2 re-estimated with wealth controls (+ stratum bootstrap CIs)
    sat = pd.read_parquet(MET / f"{RESNET}_preds.parquet")[["DHSID_EA", "y_pred"]]
    satf = pd.read_parquet(MET / f"{SANEF}_preds.parquet")[["DHSID_EA", "y_pred"]].rename(
        columns={"y_pred": "y_pred_f"})
    e = d.merge(sat, on="DHSID_EA", how="left").merge(satf, on="DHSID_EA", how="left")
    e["m"], e["m2"] = e.y_pred, e.y_pred ** 2
    e["mf"], e["mf2"] = e.y_pred_f, e.y_pred_f ** 2
    e["terc"] = e.groupby("stratum").y_pred.transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    e["sub"] = e.stratum + "|" + e.terc.astype(str)

    def variants(x: pd.DataFrame) -> dict:
        sub = x[x.groupby("sub").asset_index.transform("size") >= 8]
        return {"base": _slope(x),
                "ctrl_resnet_wealth_and_square": _slope(x, controls=("m", "m2")),
                "ctrl_sanef_wealth_and_square": _slope(x, controls=("mf", "mf2")),
                "strata_x_satellite_wealth_tercile": _slope(sub, by="sub")}

    point = variants(e)
    keys = e.stratum.unique()
    pos = {k: ix for k, ix in e.groupby("stratum").indices.items()}
    boots = {k: [] for k in point}
    for _ in range(500):
        take = rng.choice(keys, len(keys), replace=True)
        bi = np.concatenate([pos[k] for k in take])
        bb = e.iloc[bi].copy()
        bb["stratum"] = np.repeat(np.arange(len(take)), [len(pos[k]) for k in take]).astype(str)
        bb["sub"] = bb.stratum + "|" + bb.terc.astype(str)
        for k, v in variants(bb).items():
            boots[k].append(v)
    s2 = {k: {"s2": round(v, 3), "ci95_stratum_bootstrap": _ci(boots[k])}
          for k, v in point.items()}
    s2["note"] = ("wealth controls use satellite-predicted wealth (out-of-sample for val/test "
                  "countries); controlling for the label itself is mechanical because d^2 is a "
                  "function of y. Shipped band: [1.15, 3.74]. 500 stratum-bootstrap draws.")
    s2["check_reproduces_shipped_s2"] = round(fit_s2_within_strata(allc, quiet=True)["s2"], 3)

    # (d) share of variation in n that is within strata
    def within_share(x: pd.DataFrame, col: str) -> float:
        v = x[col]
        return float(((v - x.groupby("stratum")[col].transform("mean")) ** 2).sum()
                     / ((v - v.mean()) ** 2).sum())
    allc2 = _strata(allc, min_k=1)
    allc2["inv_n"] = 1 / allc2.n_asset
    share = {"estimation_sample": {"n": round(within_share(d, "n_asset"), 4),
                                   "inv_n": round(within_share(d, "inv_n"), 4),
                                   "clusters": int(len(d)), "strata": int(d.stratum.nunique())},
             "all_clusters": {"n": round(within_share(allc2, "n_asset"), 4),
                              "inv_n": round(within_share(allc2, "inv_n"), 4),
                              "clusters": int(len(allc2))},
             "note": "within-stratum sum of squares / total sum of squares (1 - between share)"}

    # (e) evidence on the SOURCE of within-stratum variation in n
    mode = d.groupby("stratum").n_asset.transform(lambda s: s.mode().iloc[0])
    mx = d.groupby("stratum").n_asset.transform("max")
    dev = d.n_asset - mode
    has_w = d.n_water.notna()
    src = {
        "deviation_from_stratum_mode": {
            "share_below": round(float((dev < 0).mean()), 3),
            "share_at": round(float((dev == 0).mean()), 3),
            "share_above": round(float((dev > 0).mean()), 3),
            "share_more_than_3_above": round(float((dev > 3).mean()), 3),
            "mean": round(float(dev.mean()), 3),
            "skewness": round(float(dev.skew()), 3)},
        "share_of_within_stratum_SS_from_clusters_below_mode": round(float(
            ((d.n_asset - d.groupby('stratum').n_asset.transform('mean')) ** 2)[dev < 0].sum()
            / ((d.n_asset - d.groupby('stratum').n_asset.transform('mean')) ** 2).sum()), 3),
        "median_gap_to_stratum_max": float((mx - d.n_asset).median()),
        "n_asset_vs_n_water": {
            "share_clusters_n_water_gt_n_asset": round(float((d.n_water[has_w] > d.n_asset[has_w]).mean()), 3),
            "share_clusters_n_water_lt_n_asset": round(float((d.n_water[has_w] < d.n_asset[has_w]).mean()), 3),
            "median_difference_when_gt": float((d.n_water - d.n_asset)[has_w & (d.n_water > d.n_asset)].median())
            if (has_w & (d.n_water > d.n_asset)).any() else 0.0},
        "what_public_data_can_and_cannot_show": (
            "The public cluster file reports only n (households entering the asset index); "
            "it does not report the selected take, household result codes or vacant dwellings. "
            "Direct evidence that the within-stratum variation is non-response would need the "
            "DHS household recode (HV015 result codes) or the survey's response-rate tables. "
            "The public data show (i) n piles up at a stratum mode with a left tail, the "
            "pattern a fixed take with losses produces, and (ii) a share of clusters lies "
            "ABOVE the mode, which a pure fixed-take-minus-non-response story cannot produce."),
    }
    # (f) where the identifying 1/n variation comes from
    xw = d.inv_n - d.groupby("stratum").inv_n.transform("mean")
    wgt = xw ** 2
    d["svy"] = d.DHSID_EA.str[:10]
    coeg = d.cname.isin(["CO", "EG"])

    def pattern(m):
        return {"share_clusters": round(float(m.mean()), 3),
                "share_identifying_weight": round(float(wgt[m].sum() / wgt.sum()), 3),
                "share_below_mode": round(float((dev[m] < 0).mean()), 3),
                "share_at_mode": round(float((dev[m] == 0).mean()), 3),
                "share_above_mode": round(float((dev[m] > 0).mean()), 3),
                "share_more_than_3_above": round(float((dev[m] > 3).mean()), 3),
                "skewness_of_deviation": round(float(dev[m].skew()), 2),
                "median_n": float(d.n_asset[m].median())}
    exc = e[~e.cname.isin(["CO", "EG"])]
    src["f_identification"] = {
        "identifying_weight": "sum over clusters of (1/n - stratum mean of 1/n)^2",
        "share_weight_below_mode": round(float(wgt[dev < 0].sum() / wgt.sum()), 3),
        "share_weight_above_mode": round(float(wgt[dev > 0].sum() / wgt.sum()), 3),
        "top_surveys_by_weight": (wgt.groupby(d.svy).sum() / wgt.sum()).sort_values(
            ascending=False).head(5).round(3).to_dict(),
        "CO_and_EG": pattern(coeg), "all_other_countries": pattern(~coeg),
        "n_range": {s: [int(d.n_asset[d.svy == s].min()), int(d.n_asset[d.svy == s].max())]
                    for s in ("CO-2010-6#", "EG-2014-6#")},
        "s2_excluding_CO_EG": round(_slope(exc), 3),
        "s2_CO_EG_only": round(_slope(e[e.cname.isin(["CO", "EG"])]), 3)}
    _write("cr2_sample_size_within_strata", {
        "strata": "country x urban/rural x survey year x DHS admin-1, >= 8 clusters (the estimator's strata)",
        "n_column": "n_asset: households contributing to the cluster asset index",
        "clusters": int(len(d)), "n_strata": int(d.stratum.nunique()),
        "a_pooled_within_stratum": corr, "b_per_stratum": per_stratum,
        "c_s2_with_wealth_controls": s2, "d_within_strata_share_of_n_variation": share,
        "e_source_of_n_variation": src})


# --------------------------------------------------------------------------- #
# cr3  district change on time-stable GADM admin-1 units
# --------------------------------------------------------------------------- #
def _gadm_assign(df: pd.DataFrame) -> pd.DataFrame:
    import geopandas as gpd
    out = []
    stats = {"inside": 0, "nearest": 0, "dropped_no_coords": 0}
    for c, g in df.groupby("cname"):
        poly = gpd.read_file(GADM_DIR / f"gadm41_{ISO3[c]}_1.json")[["GID_1", "NAME_1", "geometry"]]
        ok = g[(g.lat.abs() > 1e-6) | (g.lon.abs() > 1e-6)]
        stats["dropped_no_coords"] += int(len(g) - len(ok))
        pts = gpd.GeoDataFrame(ok, geometry=gpd.points_from_xy(ok.lon, ok.lat), crs="EPSG:4326")
        j = gpd.sjoin(pts, poly, how="left", predicate="within")
        j = j[~j.index.duplicated()]
        miss = j.GID_1.isna()
        stats["inside"] += int((~miss).sum())
        if miss.any():
            utm = pts.estimate_utm_crs()
            nn = gpd.sjoin_nearest(pts[miss.values].to_crs(utm), poly.to_crs(utm), how="left")
            nn = nn[~nn.index.duplicated()]
            j.loc[miss, "GID_1"] = nn.GID_1.values
            j.loc[miss, "NAME_1"] = nn.NAME_1.values
            stats["nearest"] += int(miss.sum())
        out.append(pd.DataFrame(j.drop(columns=["geometry", "index_right"], errors="ignore")))
    return pd.concat(out), stats


def _aggregate(preds: pd.DataFrame, unit: str, min_clusters: int = 5) -> pd.DataFrame:
    """Mirror of change_admin.aggregate_units (n-weighted means, exact var_a)
    plus the displacement-noise term of the district mean."""
    d = attach_true_var_a(preds)
    disp = _disp()
    d["disp"] = d.urban.astype(str).str.upper().str[0].map(disp)
    rows = []
    for (c, u, y), g in d.groupby(["cname", unit, "year"]):
        if len(g) < min_clusters:
            continue
        n = g.n_hh.values
        N = n.sum()
        w = n / N
        rows.append({"cname": c, "unit": u, "year": y,
                     "yt": float(np.sum(w * g.y_true)), "yp": float(np.sum(w * g.y_pred)),
                     "N": float(N), "k": int(len(g)),
                     "var_a": float(np.sum(n * g.s2.values) / N ** 2),
                     "var_disp": float(np.sum(w ** 2 * g.disp.values)),
                     "split": g.split.iloc[0]})
    return pd.DataFrame(rows)


def _pairs(units: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (c, u), g in units.groupby(["cname", "unit"]):
        a = g.sort_values("year").to_dict("records")
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if a[j]["year"] - a[i]["year"] < config.PAIR_MIN_YEAR_GAP:
                    continue
                rows.append({"cname": c, "unit": u, "year1": a[i]["year"], "year2": a[j]["year"],
                             "dy": a[j]["yt"] - a[i]["yt"], "dp": a[j]["yp"] - a[i]["yp"],
                             "var_a": a[i]["var_a"] + a[j]["var_a"],
                             "var_disp": a[i]["var_disp"] + a[j]["var_disp"],
                             "k1": a[i]["k"], "k2": a[j]["k"], "yp1": a[i]["yp"], "yp2": a[j]["yp"],
                             "N1": a[i]["N"], "N2": a[j]["N"]})
    p = pd.DataFrame(rows)
    p["split"] = np.where(p.year2 <= 2012, "train",
                          np.where(p.year2 <= config.DELTA_TRAIN_MAX_YEAR, "val", "test"))
    return p


def _district_block(t: pd.DataFrame, rng) -> dict:
    lam = 1 - t.var_a.mean() / t.dy.var(ddof=0)
    lam_d = 1 - (t.var_a.mean() + t.var_disp.mean()) / t.dy.var(ddof=0)
    r2 = _r2(t.dy, t.dp)
    groups = {k: g for k, g in t.groupby("cname")}
    keys = list(groups)
    bs = {"r2": [], "lambda": [], "lambda_disp": [], "r2_corrected": []}
    for _ in range(B):
        g = pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        v = g.dy.var(ddof=0)
        rr, ll = _r2(g.dy, g.dp), 1 - g.var_a.mean() / v
        bs["r2"].append(rr)
        bs["lambda"].append(ll)
        bs["lambda_disp"].append(1 - (g.var_a.mean() + g.var_disp.mean()) / v)
        bs["r2_corrected"].append(rr / ll)
    return {"n_pairs": int(len(t)), "n_districts": int(t.groupby(["cname", "unit"]).ngroups),
            "n_countries": int(t.cname.nunique()),
            "median_clusters_per_district_year": float(np.median(np.r_[t.k1, t.k2])),
            "r2": round(r2, 4), "r2_ci95_country": _ci(bs["r2"]),
            "lambda": round(float(lam), 4), "lambda_ci95_country": _ci(bs["lambda"]),
            "r2_corrected": round(r2 / lam, 4), "r2_corrected_ci95_country": _ci(bs["r2_corrected"]),
            "lambda_with_displacement": round(float(lam_d), 4),
            "lambda_with_displacement_ci95_country": _ci(bs["lambda_disp"]),
            "per_country_pairs": t.cname.value_counts().to_dict()}


def _district_scatter(g: pd.DataFrame) -> None:
    """Same style as figures.py district_change_scatter, on GADM units."""
    from .figures import COL_W, OI, plt
    fdir = config.PROJECT_ROOT / "camera_ready" / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(COL_W, COL_W))
    ax.scatter(g.dy, g.dp, s=8, alpha=0.45, color=OI["blue"], linewidths=0)
    lo, hi = float(min(g.dy.min(), g.dp.min())), float(max(g.dy.max(), g.dp.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set(xlabel="true district asset change", ylabel="predicted district change")
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"district_change_scatter_gadm.{ext}", bbox_inches="tight")
    plt.close(fig)


def cr3() -> None:
    idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "lat", "lon", "adm1dhs"]]
    res = {"protocol": ("Held-out (val+test) country clusters; district-year = all clusters of a "
                        "unit in one survey year (>=5 clusters), n-weighted means; pairs of the "
                        "same unit >=3 years apart; test = second round >= 2015 (the Table 2 "
                        "protocol). Difference-of-levels predictor. Country-clustered bootstrap "
                        f"(B={B}). lambda = 1 - mean(var_a)/Var(dy); lambda_with_displacement "
                        "adds sum_i w_i^2 sigma_disp^2(urban_i) per round (the Eq. 8 term)."),
           "gadm": "GADM 4.1 level-1 polygons (current boundaries, same polygons for every round); "
                   "clusters assigned by point-in-polygon on the released (displaced) coordinates, "
                   "nearest polygon for points falling just outside (coast/borders)"}
    assign = None
    for src in (RESNET, SANEF):
        rng = np.random.default_rng(config.SEED)
        p = pd.read_parquet(MET / f"{src}_preds.parquet")
        p = p[p.split.isin(["val", "test"])].merge(idx, on="DHSID_EA", how="left")
        if assign is None:
            assign, stats = _gadm_assign(p[["DHSID_EA", "cname", "lat", "lon"]].drop_duplicates("DHSID_EA"))
            res["assignment"] = stats
            a1 = p.merge(assign[["DHSID_EA", "GID_1"]], on="DHSID_EA")
            # how often does the survey's own admin-1 code map to >1 GADM unit (or vice versa)?
            many = a1.groupby(["cname", "adm1dhs"]).GID_1.nunique()
            res["adm1dhs_vs_gadm"] = {
                "share_clusters_whose_adm1dhs_unit_is_split_across_gadm_units": round(float(
                    a1.set_index(["cname", "adm1dhs"]).index.map(many).to_series().gt(1).mean()), 3)}
        q = p.merge(assign[["DHSID_EA", "GID_1"]], on="DHSID_EA", how="inner")
        out = {}
        for unit, lab in (("adm1dhs", "survey_admin1_codes_as_submitted"),
                          ("GID_1", "gadm41_time_stable_admin1")):
            pr = _pairs(_aggregate(q if unit == "GID_1" else p, unit))
            out[lab] = _district_block(pr[pr.split == "test"], rng)
        g = _pairs(_aggregate(q, "GID_1"))
        g = g[g.split == "test"]
        g10 = _pairs(_aggregate(q, "GID_1", min_clusters=10))
        out["gadm41_robustness"] = {
            "excluding_TZ": {k: v for k, v in _district_block(g[g.cname != "TZ"], rng).items()
                             if k != "per_country_pairs"},
            "min_10_clusters_per_district_year": {
                k: v for k, v in _district_block(g10[g10.split == "test"], rng).items()
                if k != "per_country_pairs"},
            "leave_one_country_out_r2": {c: round(_r2(g[g.cname != c].dy, g[g.cname != c].dp), 3)
                                         for c in sorted(g.cname.unique())}}
        # the two variants Sec. 4.4 quotes: test-country clusters only, and ridge de-biasing
        qt = q[q.split == "test"]
        gt = _pairs(_aggregate(qt, "GID_1"))
        out["gadm41_robustness"]["test_countries_only"] = {
            k: v for k, v in _district_block(gt[gt.split == "test"], rng).items() if k != "per_country_pairs"}
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        allp = _pairs(_aggregate(q, "GID_1"))
        feats = ["dp", "yp1", "yp2", "N1", "N2"]
        tr = allp[allp.split == "train"]
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(tr[feats].values, tr.dy.values)
        te = allp[allp.split == "test"]
        out["gadm41_robustness"]["ridge_debias"] = {
            "n_train_pairs": int(len(tr)), "r2_test": round(_r2(te.dy, m.predict(te[feats].values)), 4),
            "r2_plain_difference": round(_r2(te.dy, te.dp), 4)}
        # district gap decomposition on GADM units (replaces gap_decomposition_admin.json)
        from .noise_model import gap_decomposition
        full = attach_true_var_a(pd.read_parquet(MET / f"{src}_preds.parquet"))
        lt = full[full.split == "test"]
        r2_lvl = _r2(lt.y_true, lt.y_pred)
        lam_lvl = 1 - lt.var_a_true.mean() / lt.y_true.var(ddof=0)
        dec = gap_decomposition(r2_lvl, float(lam_lvl), out["gadm41_time_stable_admin1"]["r2"],
                                out["gadm41_time_stable_admin1"]["lambda"])
        out["gadm41_district_gap_decomposition"] = {k: round(float(v), 4) for k, v in dec.items()}
        g.assign(source=src).to_parquet(MET / f"delta_admin_gadm_{src}_test_pairs.parquet", index=False)
        if src == RESNET:
            _district_scatter(g)
        res[src] = {"label": SRC_LABEL[src], **out}
    sub = res[RESNET]["survey_admin1_codes_as_submitted"]
    res["check_reproduces_submitted_table2"] = {"n_pairs": sub["n_pairs"], "r2": sub["r2"],
                                                "expected": {"n_pairs": 316, "r2": 0.4905}}
    _write("cr3_district_change_gadm", res)


# --------------------------------------------------------------------------- #
# cr4  Nigeria GHS-Panel: full EA keys + cross-wave covariance
# --------------------------------------------------------------------------- #
def _ng_indices(seed: int = config.SEED) -> pd.DataFrame:
    """Household index under the three constructions quoted in July
    (PC1, sum of first 5 PCs, simple additive), same features as lsms_validate."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from . import lsms_validate as L
    d = pd.read_csv(L.LSMS_DIR / L.HOUSING, low_memory=False)
    d = d.drop_duplicates(subset=["wave", "ea", "hhid"], keep="first")
    feats = []
    for c in d.columns:
        if c in L.ID_COLS or c.endswith("_os") or c == "ric":
            continue
        s = pd.to_numeric(d[c], errors="coerce")
        if 2 <= s.nunique(dropna=True) <= 15 and s.notna().mean() > 0.5:
            feats.append(c)
    X = pd.get_dummies(d[feats].apply(pd.to_numeric, errors="coerce")
                       .astype("Int64").astype("object"), dummy_na=False).astype(float).fillna(0.0)
    Xs = StandardScaler().fit_transform(X)
    pcs = PCA(n_components=5, random_state=seed).fit(Xs)
    sc = pcs.transform(Xs)
    z = lambda v: (v - v.mean()) / v.std()
    orient = lambda v: v if np.corrcoef(v, Xs.mean(1))[0, 1] >= 0 else -v
    out = d[["wave", "state", "lga", "ea", "hhid"]].copy()
    out["pc1"] = z(orient(sc[:, 0]))
    out["pc5sum"] = z(orient(sc[:, :5].sum(1)))      # plain sum of the 5 PC scores (as in July)
    out["additive"] = z(orient(Xs.mean(1)))
    return out, {"n_features": len(feats), "n_dummies": X.shape[1],
                 "pc1_explained_pct": round(100 * float(pcs.explained_variance_ratio_[0]), 1)}


def _ng_shipped(hh: pd.DataFrame, col: str, waves=(1, 2)) -> float:
    """The submitted computation: groups keyed (wave, ea) only, independent-draw formula."""
    g = hh.groupby(["wave", "ea"])[col]
    ea = pd.DataFrame({"mean": g.mean(), "n": g.size(), "s2": g.var(ddof=1)}).reset_index()
    ea = ea[ea.n >= 3].dropna()
    w = ea.pivot_table(index="ea", columns="wave", values=["mean", "n", "s2"]).dropna()
    a, b = waves
    dd = (w[("mean", b)] - w[("mean", a)]).values
    samp = np.mean(w[("s2", a)] / w[("n", a)] + w[("s2", b)] / w[("n", b)])
    return float(100 * samp / np.var(dd))


def _ng_panel(hh: pd.DataFrame, col: str, waves=(1, 2), rng=None) -> dict:
    a, b = waves
    rows = []
    for ea, g in hh[hh.wave.isin(waves)].groupby("EA"):
        w1, w2 = g[g.wave == a], g[g.wave == b]
        if len(w1) < 3 or len(w2) < 3:
            continue
        m = w1.merge(w2, on="hhid", suffixes=("1", "2"))
        c12 = (float(np.cov(m[f"{col}1"], m[f"{col}2"])[0, 1]) if len(m) >= 3 else 0.0)
        rows.append({"EA": ea, "d": w2[col].mean() - w1[col].mean(),
                     "s1": w1[col].var(ddof=1), "s2": w2[col].var(ddof=1),
                     "n1": len(w1), "n2": len(w2), "m": len(m), "c12": c12})
    e = pd.DataFrame(rows)

    def shares(x: pd.DataFrame) -> tuple[float, float, float]:
        tot = float(x.d.var(ddof=0))
        ind = float((x.s1 / x.n1 + x.s2 / x.n2).mean())
        pan = float((x.s1 / x.n1 + x.s2 / x.n2 - 2 * x.m * x.c12 / (x.n1 * x.n2)).mean())
        return 100 * pan / tot, 100 * ind / tot, tot
    pan, ind, tot = shares(e)
    out = {"waves": list(waves), "panel_EAs": int(len(e)),
           "var_change_total": round(tot, 4),
           "sampling_share_panel_pct": round(pan, 1),
           "real_change_share_panel_pct": round(100 - pan, 1),
           "sampling_share_fresh_draw_counterfactual_pct": round(ind, 1)}
    if rng is not None:
        bs = []
        for _ in range(2000):
            bs.append(shares(e.iloc[rng.integers(0, len(e), len(e))])[:2])
        bs = np.array(bs)
        out["sampling_share_panel_ci95_EA_bootstrap"] = _ci(bs[:, 0], nd=1)
        out["sampling_share_fresh_draw_ci95_EA_bootstrap"] = _ci(bs[:, 1], nd=1)
    return out, e


def cr4() -> None:
    rng = np.random.default_rng(config.SEED)
    hh, meta = _ng_indices()
    hh["EA"] = hh.state.astype(str) + "_" + hh.lga.astype(str) + "_" + hh.ea.astype(str)
    res = {"dataset": "LSMS-ISA Nigeria GHS-Panel (NUPD), housing module V; household index = "
                      "PCA on dummy-coded housing characteristics, pooled over all waves",
           "index_meta": meta,
           "ea_key": "state x LGA x EA (the GHS 'ea' code is unique only within state x LGA)",
           "formula": ("sampling variance of an EA's change = s1^2/n1 + s2^2/n2 - 2 m c12/(n1 n2), "
                       "m = households interviewed in both waves, c12 = their within-EA cross-wave "
                       "covariance; fresh-draw counterfactual drops the covariance term (DHS-style "
                       "independent samples at the same EAs)")}

    # A. provenance of the submitted 78-82% and 96%
    prov = {k: round(_ng_shipped(hh, k), 1) for k in ("pc1", "pc5sum", "additive")}
    noisy = hh.copy()
    noisy["pc1_noise"] = noisy.pc1 + np.random.default_rng(0).normal(0, 1.0, len(noisy))
    prov["pc1_plus_N01_noise_seed0"] = round(_ng_shipped(noisy, "pc1_noise"), 1)
    seeds_old, seeds_new = [], []
    for s in range(20):
        nz = hh.copy()
        nz["nz"] = nz.pc1 + np.random.default_rng(s).normal(0, 1.0, len(nz))
        seeds_old.append(_ng_shipped(nz, "nz"))
        seeds_new.append(_ng_panel(nz, "nz", (1, 2))[0]["sampling_share_panel_pct"])
    prov["pc1_plus_N01_noise_20_seeds"] = {"mean": round(float(np.mean(seeds_old)), 1),
                                           "min": round(float(np.min(seeds_old)), 1),
                                           "max": round(float(np.max(seeds_old)), 1)}
    res["A_provenance_of_submitted_numbers"] = {
        "recomputed_with_submitted_method": prov,
        "submitted": {"pc1": 82.0, "pc5sum": 79.1, "additive": 77.8, "noise_injection": 96.4},
        "explanation": ("82.0 = PC1 index (the value in lsms_validation.json); 79.1 = plain sum of "
                        "the first five PC scores; 77.8 = simple additive index (mean of the "
                        "standardised dummies). 78-82% is the range over these three index "
                        "constructions. 96.4 = PC1 plus N(0,1) household noise, one draw (seed 0); "
                        "the same control gives 92.9-101% across seeds, so it was a single noisy "
                        "draw, not a stable figure. The last three were produced in a July "
                        "robustness run, recorded in the internal notes, and never written to "
                        "lsms_validation.json. All four use the merged (wave, ea) key and the "
                        "independent-draw formula, so none of them survives the correction.")}

    # B. corrected: per-EA re-interviews, cross-wave correlation, sampling share
    main, e = _ng_panel(hh, "pc1", (1, 2), rng)
    pairs = hh[hh.wave.isin([1, 2])].pivot_table(index=["EA", "hhid"], columns="wave",
                                                 values="pc1").dropna()
    cen = pairs - pairs.groupby(level="EA").transform("mean")
    res["B_corrected_waves_1_2"] = {
        **main,
        "reinterviewed_households_per_EA": {
            "mean": round(float(e.m.mean()), 2), "median": float(e.m.median()),
            "iqr": _ci(e.m, (25, 75), 1), "min": int(e.m.min()), "max": int(e.m.max()),
            "share_of_wave2_households_reinterviewed": round(float((e.m / e.n2).mean()), 3)},
        "households_per_EA_wave1_median": float(e.n1.median()),
        "cross_wave_correlation": {
            "pooled_households": round(float(np.corrcoef(pairs[1], pairs[2])[0, 1]), 3),
            "within_EA_households": round(float(np.corrcoef(cen[1], cen[2])[0, 1]), 3),
            "mean_c12": round(float(e.c12.mean()), 4),
            "mean_within_EA_s2_wave1": round(float(e.s1.mean()), 4),
            "mean_within_EA_s2_wave2": round(float(e.s2.mean()), 4),
            "note": ("the WITHIN-EA correlation is the one that enters the variance of an EA's "
                     "change; the pooled figure (0.88) mostly reflects between-EA wealth "
                     "differences")}}

    # C. robustness: index construction, noise injection, wave pairs
    rob = {}
    for col in ("pc1", "pc5sum", "additive"):
        rob[col] = _ng_panel(hh, col, (1, 2), np.random.default_rng(config.SEED))[0]
    rob["pc1_plus_N01_noise_20_seeds_panel_share"] = {
        "mean": round(float(np.mean(seeds_new)), 1), "min": round(float(np.min(seeds_new)), 1),
        "max": round(float(np.max(seeds_new)), 1),
        "note": "index measurement error pushes the sampling share UP"}
    rob["waves_available_in_housing_module"] = sorted(int(w) for w in hh.wave.unique())
    res["C_robustness"] = rob
    _write("cr4_nigeria_panel", res)


# --------------------------------------------------------------------------- #
# cr6  pseudo-panel change-variance split (Sec. 3.7)
# --------------------------------------------------------------------------- #
def cr6() -> None:
    rng = np.random.default_rng(config.SEED)
    s2g, grp = _s2_groups()
    sv = {u: pd.read_csv(MET / f"semivariogram_{u}.csv") for u in ("U", "R")}
    disp = _disp()

    def gamma(u: str, h: np.ndarray, how: str) -> np.ndarray:
        t = sv[u]
        if how == "bin":
            b = np.clip(np.floor(h).astype(int), 0, len(t) - 1)
            return t.spatial.values[b]
        return np.interp(h, t.lag_km.values, t.spatial.values)

    def split(p: pd.DataFrame, how: str) -> dict:
        u = p.urban.astype(str).str.upper().str[0].values
        s2 = np.array([grp.get(x, s2g) for x in u])
        samp = s2 / p.n1.values + s2 / p.n2.values
        if how == "full_radius":
            mis = 2 * np.array([disp[x] for x in u])
        else:
            mis = np.where(u == "U", 2 * gamma("U", p.dist_km.values, how),
                           2 * gamma("R", p.dist_km.values, how))
        v = float((p.y2 - p.y1).var(ddof=0))
        S, M = float(samp.mean()), float(mis.mean())
        return {"var_dy": v, "sampling": S, "mismatch": M, "real": v - S - M,
                "sampling_pct": 100 * S / v, "mismatch_pct": 100 * M / v,
                "real_pct": 100 * (v - S - M) / v}

    pairs = pd.read_parquet(OUT / "pairs_repeated.parquet")
    res = {"pairs": "pairs_repeated.parquet: 13,378 pairs, 2 km urban / 5 km rural, median separation 1.31 km",
           "method": ("sampling = s_g^2/n1 + s_g^2/n2 (urban/rural s^2); mismatch = 2 x spatial "
                      "semivariance gamma(h) from semivariogram_{U,R}.csv (sampling component "
                      "already removed) evaluated at each pair's separation h; real = remainder"),
           "urban_share": round(float((pairs.urban.astype(str).str[0] == "U").mean()), 3)}
    for how, lab in (("bin", "A_actual_separation_bin_lookup"),
                     ("interp", "B_actual_separation_interpolated"),
                     ("full_radius", "C_full_2_5km_radius_for_every_pair")):
        sp = split(pairs, how)
        groups = {k: g for k, g in pairs.groupby("cname")}
        keys = list(groups)
        bs = [split(pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)]), how)
              for _ in range(1000)]
        res[lab] = {**{k: round(v, 4 if "pct" not in k else 1) for k, v in sp.items()},
                    **{f"{k}_ci95_country": _ci([b[k] for b in bs], nd=1)
                       for k in ("sampling_pct", "mismatch_pct", "real_pct")},
                    "real_change_variance_ci95_country": _ci([b["real"] for b in bs])}
        for u in ("U", "R"):
            res[lab][f"split_{u}"] = {k: round(v, 1) for k, v in
                                     split(pairs[pairs.urban.astype(str).str[0] == u], how).items()
                                     if "pct" in k}
    res["recommendation"] = ("A (each pair's actual separation). Mismatch between two places grows "
                             "with their distance; C assumes every pair sits at the maximal 2/5 km "
                             "separation although the median is 1.31 km, so it overstates mismatch "
                             "for rural pairs, where the semivariogram still rises.")
    _write("cr6_pseudopanel_variance_split", res)


# --------------------------------------------------------------------------- #
# cr7  Fig. 2 tiles
# --------------------------------------------------------------------------- #
def cr7() -> None:
    p = pd.read_parquet(MET / f"{SANEF}_preds.parquet")
    md = pd.read_csv(OUT / "figures" / "uncertainty" / "tiles" / "tiles_metadata.csv")
    te = p[p.split == "test"].copy()
    te["sigma_e"] = np.sqrt(te.var_e)
    q = lambda v: round(float((te.sigma_e < v).mean()), 3)
    t = p.set_index("DHSID_EA").loc[md.DHSID_EA]
    tiles = []
    for (_, m), (_, r) in zip(md.iterrows(), t.iterrows()):
        se = float(np.sqrt(r.var_e))
        tiles.append({"tile": m.tile, "DHSID_EA": m.DHSID_EA, "n": int(r.n_hh),
                      "urban": str(r.urban), "label": round(float(r.y_true), 3),
                      "prediction": round(float(r.y_pred), 3),
                      "abs_error": round(abs(float(r.y_true - r.y_pred)), 3),
                      "sigma_a": round(float(np.sqrt(r.var_a)), 3), "sigma_e": round(se, 3),
                      "sigma_tot": round(float(np.sqrt(r.var_tot)), 3),
                      "sigma_e_percentile_in_test": q(se),
                      "share_of_var_tot_from_survey": round(float(r.var_a / r.var_tot), 3)})
    # replacement candidates for (c): large n, low model error, accurate
    idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "has_image"]]
    c = te.merge(idx, on="DHSID_EA")
    c = c[(c.has_image) & (c.n_hh >= 30) & (c.sigma_e <= te.sigma_e.quantile(0.10))
          & ((c.y_true - c.y_pred).abs() <= 0.10)].copy()
    c["sigma_a"] = np.sqrt(c.var_a)
    c["sigma_tot"] = np.sqrt(c.var_tot)
    c = c.sort_values("sigma_tot").head(5)
    # render the candidates exactly like the shipped tiles (no text in image)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import _rgb
    from .utils import load_npz
    tdir = config.PROJECT_ROOT / "camera_ready" / "fig2_candidates"
    tdir.mkdir(parents=True, exist_ok=True)
    paths = pd.read_parquet(config.INDEX_PARQUET).set_index("DHSID_EA").npz_path
    for r in c.head(3).itertuples():
        fig = plt.figure(figsize=(2.4, 2.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(_rgb(load_npz(paths[r.DHSID_EA])))
        ax.axis("off")
        stem = tdir / r.DHSID_EA.replace("#", "")
        fig.savefig(f"{stem}.png", bbox_inches="tight")
        fig.savefig(f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
    _write("cr7_fig2_tiles", {
        "model": f"{SANEF}_preds.parquet (SANE-F, test split)",
        "test_sigma_e_quantiles": {str(k): round(float(v), 3) for k, v in
                                   te.sigma_e.quantile([.1, .25, .5, .75, .9]).items()},
        "tiles": tiles,
        "panel_c_candidates_low_sigma_e": [
            {"DHSID_EA": r.DHSID_EA, "n": int(r.n_hh), "urban": str(r.urban),
             "label": round(float(r.y_true), 3), "prediction": round(float(r.y_pred), 3),
             "sigma_a": round(float(r.sigma_a), 3), "sigma_e": round(float(r.sigma_e), 3),
             "sigma_tot": round(float(r.sigma_tot), 3)} for r in c.itertuples()]})


# --------------------------------------------------------------------------- #
# cr8  optional: country-clustered CIs for cluster-change r^2 and lambda
# --------------------------------------------------------------------------- #
def cr8() -> None:
    rng = np.random.default_rng(config.SEED)
    s2g, grp = _s2_groups()
    disp = _disp()
    t = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet")
    t = t[t.split == "test"].copy()
    u = t.urban.astype(str).str[0]
    s2 = u.map(lambda x: grp.get(x, s2g)).astype(float)
    t["va"] = s2 / t.n1 + s2 / t.n2
    t["vd"] = 2 * u.map(disp)

    def stat(g):
        v = g.y_true.var(ddof=0)
        lam = 1 - g.va.mean() / v
        r2 = _r2(g.y_true, g.y_pred)
        return {"r2": r2, "lambda": lam, "lambda_disp": 1 - (g.va.mean() + g.vd.mean()) / v,
                "r2_corrected": r2 / lam}
    pt = stat(t)
    groups = {k: g for k, g in t.groupby("cname")}
    keys = list(groups)
    bs = [stat(pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)]))
          for _ in range(B)]
    res = {"pairs": "delta_both_nn_time test split (13,086 pairs; Table 2 cluster-change row, Siamese SANE)",
           "n_pairs": int(len(t)), "n_countries": int(len(keys)), "B": B,
           **{k: round(float(v), 4) for k, v in pt.items()},
           **{f"{k}_ci95_country": _ci([b[k] for b in bs], nd=4) for k in pt}}
    _write("cr8_cluster_change_cis", res)


# --------------------------------------------------------------------------- #
# cr9  corrected conformal coverage, fixed-s^2 fusion and Supp. E.4 components
# --------------------------------------------------------------------------- #
def cr9() -> None:
    from .consistency_checks import c1
    from .correction_checks import conformal_corrected, fusion_s2_one
    pairs5 = pd.read_parquet(OUT / "pairs_repeated.parquet")
    e4 = c1()
    om = load_json(MET / "uq_both_gls_lr0.0002_wd0.01_ema_fbn_omega2.json")
    _write("cr9_october_corrections", {
        "split_conformal": {
            "what_was_wrong": ("uq_metrics scored conformal intervals as mu +/- 1.645*q*sigma; the "
                               "split-conformal interval is mu +/- q*sigma (q = finite-sample 90% "
                               "quantile of |y - mu|/sigma on val)"),
            "corrected_test": conformal_corrected(),
            "replaces": "'over-covers under country shift (0.995)', Supp. F.7, Table 25"},
        "fusion_s2_equal_1": {
            "gain_pct_with_s2_1_in_weights": fusion_s2_one(pairs5)["s2_one_in_weights"],
            "gain_pct_as_printed_estimated_s2_in_weights": fusion_s2_one(pairs5)["estimated_s2_in_weights"],
            "note": "the printed +8.5% kept the estimated s^2 in the fusion weights"},
        "supp_E4_components": {
            "pairs": e4["pairs"], "var_dy": e4["var_dy"], "sampling": e4["sampling"],
            "displacement_2x": e4["disp_change_2x"], "two_omega2": round(2 * om.get("omega2", 0.242), 3)
            if isinstance(om, dict) else 0.484,
            "sum": e4["components_sum_with_2omega2"],
            "replaces": "displacement 0.353 -> 0.392; sum 1.14 -> 1.18 (Supp. E.4, Sec. 4.3)"}})


# --------------------------------------------------------------------------- #
# cr10  targeting (Supp. L) with the reported models
# --------------------------------------------------------------------------- #
def cr10() -> None:
    from .aid_allocation import run
    from .figures import COL_W, OI, ROW_H, plt
    models = {RESNET: "ResNet SANE", SANEF: "SANE-F",
              "uq_homo_lr0.0002_wd0.01_ema_fbn": "homoscedastic"}
    budgets = np.linspace(0.05, 0.4, 8)
    rows = []
    for f, lab in models.items():
        r = run(pd.read_parquet(MET / f"{f}_preds.parquet"), budgets)
        r["model"] = lab
        rows.append(r)
    t = pd.concat(rows, ignore_index=True)
    piv = t[t.strategy.isin(["point", "lcb"])].pivot_table(
        index=["model", "budget_frac"], columns="strategy", values="missed_poor_frac")
    piv["lcb_better"] = piv.lcb < piv.point
    at20 = t[np.isclose(t.budget_frac, 0.2)].pivot_table(index="model", columns="strategy",
                                                        values="missed_poor_frac")
    fdir = config.PROJECT_ROOT / "camera_ready" / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H))
    col = {"SANE-F": OI["blue"], "ResNet SANE": OI["sky"], "homoscedastic": OI["orange"]}
    for lab in ("SANE-F", "homoscedastic"):
        for strat, ls in (("point", "--"), ("lcb", "-")):
            g = t[(t.model == lab) & (t.strategy == strat)]
            ax.plot(g.budget_frac, g.missed_poor_frac, ls, color=col[lab], lw=1.4, marker="o", ms=2.5,
                    label=f"{lab} ({'LCB' if strat == 'lcb' else 'point'})")
    g = t[(t.model == "SANE-F") & (t.strategy == "random")]
    ax.plot(g.budget_frac, g.missed_poor_frac, ":", color=OI["grey"], lw=1, label="random")
    ax.set(xlabel="budget (fraction of clusters funded)", ylabel="poorest-quintile clusters missed")
    ax.legend(fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"aid_allocation_sanef.{ext}", bbox_inches="tight")
    plt.close(fig)
    # country-clustered bootstrap of (LCB - point) missed share, per budget
    boot = {}
    for f, lab in models.items():
        te = pd.read_parquet(MET / f"{f}_preds.parquet")
        te = te[te.split == "test"].reset_index(drop=True)
        ctry = te.cname.unique()
        groups = {c: np.flatnonzero(te.cname.values == c) for c in ctry}
        y, mu = te.y_true.values, te.y_pred.values
        lcb = mu - 1.645 * np.sqrt(np.maximum(te.var_tot.values, 1e-12))
        rng = np.random.default_rng(config.SEED)
        draws = []
        for _ in range(1000):
            ix = np.concatenate([groups[c] for c in rng.choice(ctry, len(ctry))])
            yy, poor = y[ix], y[ix] <= np.quantile(y[ix], 0.2)
            op, ol = np.argsort(mu[ix], kind="stable"), np.argsort(lcb[ix], kind="stable")
            row = []
            for frac in budgets:
                k = int(round(frac * len(yy)))
                row.append((1 - poor[ol[:k]].sum() / poor.sum()) - (1 - poor[op[:k]].sum() / poor.sum()))
            draws.append(row)
        draws = np.array(draws) * 100
        boot[lab] = {f"{b:.2f}": {"lcb_minus_point_pp_ci95": _ci(draws[:, i], nd=2),
                                  "P_lcb_better": round(float((draws[:, i] < 0).mean()), 3)}
                     for i, b in enumerate(budgets)}
    # SANE-F point ranking vs the other models' point ranking, 20% budget (paired, country bootstrap)
    P = {lab: pd.read_parquet(MET / f"{f}_preds.parquet").query("split == 'test'").set_index("DHSID_EA")
         for f, lab in models.items()}
    ix = P["SANE-F"].index.intersection(P["homoscedastic"].index).intersection(P["ResNet SANE"].index)
    P = {k: v.loc[ix] for k, v in P.items()}
    y, cn = P["SANE-F"].y_true.values, P["SANE-F"].cname.values
    cs = np.unique(cn)
    G = {c: np.flatnonzero(cn == c) for c in cs}

    def _miss(mu, yy, f=0.2):
        poor = yy <= np.quantile(yy, 0.2)
        return 1 - poor[np.argsort(mu, kind="stable")[:int(round(f * len(yy)))]].sum() / poor.sum()

    rng = np.random.default_rng(config.SEED)
    cmp = {o: [] for o in ("homoscedastic", "ResNet SANE")}
    for _ in range(B):
        i = np.concatenate([G[c] for c in rng.choice(cs, len(cs))])
        for o in cmp:
            cmp[o].append(_miss(P["SANE-F"].y_pred.values[i], y[i]) - _miss(P[o].y_pred.values[i], y[i]))
    sanef_vs = {f"SANE-F_point_minus_{o}_point_pp": {
        "estimate": round(100 * (_miss(P["SANE-F"].y_pred.values, y) - _miss(P[o].y_pred.values, y)), 2),
        "ci95": _ci(np.array(d) * 100, nd=2), "P_sanef_better": round(float((np.array(d) < 0).mean()), 3)}
        for o, d in cmp.items()}
    _write("cr10_targeting", {
        "sanef_vs_other_models_at_20pct_country_bootstrap_B3000": sanef_vs,
        "lcb_minus_point_country_bootstrap_B1000": boot,
        "protocol": ("Supp. L protocol unchanged (src.aid_allocation.run): test split, fund the K "
                     "clusters with lowest predicted wealth (point) or lowest mu - 1.645 sigma_tot "
                     "(LCB); metric = share of true poorest-quintile clusters missed"),
        "at_20pct_budget": {m: {k: round(float(v), 3) for k, v in r.items()} for m, r in at20.iterrows()},
        "lcb_beats_point_at_every_budget": {m: bool(piv.loc[m].lcb_better.all())
                                            for m in piv.index.get_level_values(0).unique()},
        "curve": t.round(4).to_dict("records")})


# --------------------------------------------------------------------------- #
# cr11  water row (Supp. G) with the water label's own s^2, two-stage recipe
# --------------------------------------------------------------------------- #
def cr11() -> None:
    W = config.PROJECT_ROOT / "outputs_water"
    runs = {"sane_2stage_water_s2": "uq_both_water_index_2stage",
            "submitted_both_fallback_s2": "uq_both_water_index_lr0.0002_wd0.01_ema_fbn",
            "homoscedastic": "uq_homo_water_index_lr0.0002_wd0.01_ema_fbn"}
    P = {k: pd.read_parquet(W / "metrics" / f"{f}_preds.parquet") for k, f in runs.items()}

    def nll(d):
        v = np.maximum(d.var_tot.values, 1e-12)
        return 0.5 * (np.log(2 * np.pi * v) + (d.y_true.values - d.y_pred.values) ** 2 / v)

    tab = {}
    for k, d in P.items():
        m = load_json(W / "metrics" / f"{runs[k]}_uq_metrics.json")
        tab[k] = {"run": runs[k]}
        for sp in ("val", "test"):
            g = d[d.split == sp]
            tab[k][sp] = {"r2": round(_r2(g.y_true, g.y_pred), 4), "nll": round(float(nll(g).mean()), 4),
                          "ece": round(float(m["splits"][sp]["ece"]), 4),
                          "cov90": round(float(m["splits"][sp]["coverage90"]), 4)}
    # paired, country-clustered bootstrap of new SANE water vs homoscedastic (test)
    a = P["sane_2stage_water_s2"].query("split == 'test'").set_index("DHSID_EA")
    h = P["homoscedastic"].query("split == 'test'").set_index("DHSID_EA").loc[a.index]
    a, h = a.reset_index(), h.reset_index()
    la, lh = nll(a), nll(h)
    ctry = a.cname.unique()
    groups = {c: np.flatnonzero(a.cname.values == c) for c in ctry}
    rng = np.random.default_rng(config.SEED)
    dn, dr = [], []
    for _ in range(B):
        ix = np.concatenate([groups[c] for c in rng.choice(ctry, len(ctry))])
        dn.append(la[ix].mean() - lh[ix].mean())
        dr.append(_r2(a.y_true.values[ix], a.y_pred.values[ix]) - _r2(h.y_true.values[ix], h.y_pred.values[ix]))
    dn, dr = np.array(dn), np.array(dr)
    s2 = load_json(W / "s2_estimates.json")
    _write("cr11_water_row", {
        "s2_water": {"s2": round(s2["s2_global"], 3), "t": round(s2["fit"].get("t", float("nan")), 2),
                     "ci95": [round(x, 2) for x in s2["bootstrap"]["s2_ci"]],
                     "groups": {k: round(v, 2) for k, v in s2["groups"].items()},
                     "lambda_level_ci95": [round(x, 3) for x in s2["bootstrap"]["lambda_level_ci"]]},
        "recipe": ("stage 1 anchored (lr 2e-4, wd 0.01, EMA 0.998, frozen BN, 1 warm-up epoch; "
                   "early-stopped on val r2); stage 2 both, variance head only (--freeze-mean, 5 epochs); "
                   "scripts/run_water_2stage.sh; single seed (42)"),
        "models": tab,
        "sane_minus_homo_test_country_bootstrap": {
            "B": B, "n_countries": int(len(ctry)),
            "nll_diff": round(float(la.mean() - lh.mean()), 4), "nll_diff_ci95": _ci(dn, nd=4),
            "P_nll_better": round(float((dn < 0).mean()), 3),
            "r2_diff": round(float(dr.mean()), 4), "r2_diff_point": round(
                _r2(a.y_true, a.y_pred) - _r2(h.y_true, h.y_pred), 4), "r2_diff_ci95": _ci(dr, nd=4),
            "P_r2_better": round(float((dr > 0).mean()), 3)}})


# --------------------------------------------------------------------------- #
# cr12  headline ceilings and the 30% share with leave-out s^2 (CO/EG disclosure)
# --------------------------------------------------------------------------- #
def cr12() -> None:
    from .noise_model import attach_n, gap_decomposition
    est = load_json(OUT / "s2_estimates.json")
    labels = attach_n(pd.read_csv(config.LABELS_CSV).query(f"{config.TARGET}.notna()"), config.TARGET)
    coeg = labels.cname.isin(["CO", "EG"])
    fits = {"all_surveys_as_submitted": fit_s2_within_strata(labels, config.TARGET, quiet=True),
            "excluding_CO_EG": fit_s2_within_strata(labels[~coeg], config.TARGET, quiet=True),
            "CO_EG_only": fit_s2_within_strata(labels[coeg], config.TARGET, quiet=True)}
    s2_0, g0 = est["s2_global"], est["groups"]
    disp = _disp()
    U = lambda df: df.urban.astype(str).str.upper().str[0]

    lv = pd.read_parquet(MET / f"{RESNET}_preds.parquet").query("split == 'test'")
    cc = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet").query("split == 'test'")
    dg = pd.read_parquet(MET / f"delta_admin_gadm_{RESNET}_test_pairs.parquet")
    r2_l, r2_c, r2_d = _r2(lv.y_true, lv.y_pred), _r2(cc.y_true, cc.y_pred), _r2(dg.dy, dg.dp)
    vy_l, vy_c, vy_d = float(lv.y_true.var(ddof=0)), float(cc.y_true.var(ddof=0)), float(dg.dy.var(ddof=0))
    # pseudo-panel split (cr6, actual separation): sampling / mismatch / real, Var = 0.8755
    pp = pd.read_parquet(OUT / "pairs_repeated.parquet")
    vpp = float((pp.y2 - pp.y1).var(ddof=0))
    sv = {x: pd.read_csv(MET / f"semivariogram_{x}.csv") for x in ("U", "R")}

    def scen(s2g, groups, how):
        if how == "rescale":           # canonical s2-band rule: same per-cluster var_a x s2/s2_hat
            r = s2g / s2_0
            va_l, va_c, va_d = lv.var_a.values * r, cc.var_a.values * r, dg.var_a.values * r
        else:                          # re-estimated urban/rural groups
            gl = U(lv).map(lambda u: groups.get(u, s2g)).values
            gc = U(cc).map(lambda u: groups.get(u, s2g)).values
            va_l = gl / lv.n_hh.clip(lower=1).values
            va_c = gc * (1 / cc.n1.values + 1 / cc.n2.values)
            va_d = dg.var_a.values * s2g / s2_0
        dl = U(lv).map(disp).values
        dc = 2 * U(cc).map(disp).values
        raw = lambda va, vy: 1 - float(np.mean(va)) / vy
        lam_l, lam_c, lam_d = raw(va_l, vy_l), raw(va_c, vy_c), raw(va_d, vy_d)
        lam_ld, lam_cd = raw(va_l + dl, vy_l), raw(va_c + dc, vy_c)
        out = {"lambda_level": round(lam_l, 3), "lambda_change_cluster": round(lam_c, 3),
               "lambda_change_district_gadm": round(lam_d, 3),
               "lambda_level_with_disp": round(lam_ld, 3), "lambda_change_cluster_with_disp": round(lam_cd, 3),
               "sampling_share_of_var_dy_cluster_pct": round(100 * float(np.mean(va_c)) / vy_c, 1)}
        if 0 < lam_c <= 1:
            dec = gap_decomposition(r2_l, lam_l, r2_c, lam_c)
            out["headline_noise_share_of_gap_pct"] = round(100 * dec["noise_share_of_gap"], 1)
        else:
            out["headline_noise_share_of_gap_pct"] = None
        if 0 < lam_cd <= 1:
            out["noise_share_with_disp_pct"] = round(
                100 * gap_decomposition(r2_l, lam_ld, r2_c, lam_cd)["noise_share_of_gap"], 1)
        else:
            out["noise_share_with_disp_pct"] = "undefined: sampling + displacement exceed Var(dy)"
        # Sec. 3.7 split (cr6 method A) redone under this s^2: the semivariogram's sampling part
        # scales with s^2 too, so mismatch = 2 x (semivariance - scaled sampling) at each pair's h
        gn = ({u: g0[u] * s2g / s2_0 for u in g0} if how == "rescale"
              else {u: groups.get(u, s2g) for u in ("U", "R")})
        u = U(pp).values
        sg = np.array([gn[x] for x in u])
        samp = sg / pp.n1.values + sg / pp.n2.values
        mis = np.zeros(len(pp))
        for x in ("U", "R"):
            t = sv[x]
            b = np.clip(np.floor(pp.dist_km.values[u == x]).astype(int), 0, len(t) - 1)
            spat = t.semivariance.values - t.sampling.values * gn[x] / g0[x]
            mis[u == x] = 2 * spat[b]
        S, M = float(samp.mean()), float(mis.mean())
        out["sec37_split_pct"] = {"sampling": round(100 * S / vpp, 1), "mismatch": round(100 * M / vpp, 1),
                                  "real_change_remainder": round(100 * (vpp - S - M) / vpp, 1),
                                  "real_change_variance": round(vpp - S - M, 3)}
        return out

    res = {"protocol": ("Leave-out s^2: the within-stratum estimator re-run on the labels without "
                        "Colombia and Egypt (all their surveys), and on those two alone. Ceilings use the "
                        "canonical test sets (level: ResNet flagship; cluster change: delta_both_nn_time; "
                        "district change: GADM 4.1 units, cr3). 'rescale' = canonical s^2-band rule (same "
                        "per-cluster var_a x s2/2.298, as for the submitted CI band); 'groups' = urban/rural "
                        "s^2 re-estimated within the subset. lambda is reported unclipped: a value <= 0 means "
                        "the implied sampling variance alone exceeds the label variance."),
           "r2": {"level": round(r2_l, 4), "change_cluster": round(r2_c, 4), "change_district_gadm": round(r2_d, 4)}}
    for k, f in fits.items():
        grp = f.get("groups", {}) if k != "all_surveys_as_submitted" else g0
        s2g = f["s2"] if k != "all_surveys_as_submitted" else s2_0
        res[k] = {"s2": round(s2g, 3), "t": round(float(f.get("t", np.nan)), 2),
                  "n_clusters": f.get("n_clusters"), "n_strata": f.get("n_strata"),
                  "groups": {kk: round(v, 2) for kk, v in grp.items()},
                  "rescale": scen(s2g, grp, "rescale"), "groups_reestimated": scen(s2g, grp, "groups")}
    # admissibility: neighbouring same-survey clusters cannot differ by LESS than their sampling
    # noise, so semivariance(h) >= sampling(h) at every lag caps each group's s^2
    cap = {x: float((sv[x].semivariance / sv[x].sampling).min()) for x in ("U", "R")}
    res["semivariogram_admissibility"] = {
        "rule": "s2_group <= s2_group_submitted x min_h semivariance(h)/sampling(h)",
        "max_factor_over_submitted": {x: round(v, 3) for x, v in cap.items()},
        "max_admissible_group_s2": {x: round(g0[x] * cap[x], 2) for x in ("U", "R")},
        "admissible": {k: {x: bool(res[k]["groups"].get(x, 0) <= g0[x] * cap[x] + 1e-9) for x in ("U", "R")}
                       for k in fits}}
    f = min(cap.values())
    res["largest_admissible_uniform_s2"] = {
        "s2": round(s2_0 * f, 3), "factor": round(f, 3),
        "note": "canonical rescale rule at the semivariogram cap (binding group: rural, 0.5 km lag)",
        "rescale": scen(s2_0 * f, {x: g0[x] * f for x in g0}, "rescale")}
    _write("cr12_leaveout_s2", res)


# --------------------------------------------------------------------------- #
# cr13  Table 3 district fusion rows and the power sentence's cluster count on GADM units
# --------------------------------------------------------------------------- #
def _holdout(df, est_cols, target_col, unit_cols, min_members=6, reps=20, seed=config.SEED):
    """eb_fusion.holdout_validation, same RNG path, plus per-country error sums for a CI."""
    rng = np.random.default_rng(seed)
    te = df[df["split"] == "test"]
    rows = []
    for key, g in te.groupby(unit_cols):
        if len(g) < min_members:
            continue
        for _ in range(reps):
            perm = rng.permutation(len(g))
            half = len(g) // 2
            A, B_ = g.iloc[perm[:half]], g.iloc[perm[half:]]
            tgt = B_[target_col].mean()
            rows.append({"cname": key[0], **{k: (A[c].mean() - tgt) ** 2 for k, c in est_cols.items()}})
    e = pd.DataFrame(rows)
    gain = 1 - e.fused.mean() / e.raw.mean()
    pc = e.groupby("cname")[["raw", "fused"]].sum()
    rng2 = np.random.default_rng(config.SEED)
    bs = []
    for _ in range(B):
        s = pc.iloc[rng2.integers(0, len(pc), len(pc))].sum()
        bs.append(1 - s.fused / s.raw)
    return {"n_units": int(len(e) // reps), "n_countries": int(len(pc)), "reps": reps,
            "mse_raw": round(float(e.raw.mean()), 4), "mse_fused": round(float(e.fused.mean()), 4),
            "gain_pct": round(100 * gain, 2), "gain_pct_ci95_country": _ci(np.array(bs) * 100, nd=1),
            "fused_winrate": round(float((e.fused < e.raw).mean()), 3)}


def cr13() -> None:
    idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "cname", "lat", "lon", "adm1dhs"]]
    res = {"protocol": ("Table 3 district rows re-run with GADM 4.1 admin-1 units in place of the "
                        "survey's own admin-1 codes; everything else as in src.eb_fusion (test split, "
                        "50/50 within-unit split, 20 reps, >= 6 members). Country-clustered CI (B=3000) "
                        "resamples countries' summed squared errors.")}
    for src in (RESNET, SANEF):
        lvl = pd.read_parquet(MET / f"fusion_{src}_level.parquet")
        chg = pd.read_parquet(MET / f"fusion_{src}_change.parquet")
        need = pd.concat([lvl[lvl.split == "test"][["DHSID_EA"]],
                          chg[chg.split == "test"][["DHSID_EA1"]].rename(columns={"DHSID_EA1": "DHSID_EA"})])
        pts = idx[idx.DHSID_EA.isin(need.DHSID_EA)].drop_duplicates("DHSID_EA")
        assign, stats = _gadm_assign(pts[["DHSID_EA", "cname", "lat", "lon"]])
        a = assign[["DHSID_EA", "GID_1"]]
        if "adm1dhs" not in lvl:
            lvl = lvl.merge(idx[["DHSID_EA", "adm1dhs"]], on="DHSID_EA", how="left")
        lvl = lvl.merge(a, on="DHSID_EA", how="left")
        chg = chg.merge(idx[["DHSID_EA", "adm1dhs"]].rename(columns={"DHSID_EA": "DHSID_EA1"}),
                        on="DHSID_EA1", how="left").merge(a.rename(columns={"DHSID_EA": "DHSID_EA1"}),
                                                          on="DHSID_EA1", how="left")
        L = {"raw": "y_true", "fused": "y_fused", "satellite": "y_pred"}
        C = {"raw": "dy", "fused": "d_fused", "satellite": "dm"}
        out = {"gadm_assignment": stats}
        for unit, lab in (("adm1dhs", "survey_codes_as_submitted"), ("GID_1", "gadm41_time_stable")):
            out[lab] = {
                "level_within_district_holdout": _holdout(lvl, L, "y_true", ["cname", unit, "year"]),
                "change_within_district_holdout": _holdout(chg, C, "dy", ["cname", unit])}
        # cluster counts per district-year (the power sentence), level test set
        te = lvl[lvl.split == "test"]
        for unit, lab in (("adm1dhs", "survey_codes_as_submitted"), ("GID_1", "gadm41_time_stable")):
            k = te.groupby(["cname", unit, "year"]).size()
            out[lab]["clusters_per_district_year"] = {
                "district_years": int(len(k)), "district_years_ge5": int((k >= 5).sum()),
                "median_all": float(k.median()), "median_ge5": float(k[k >= 5].median()),
                "iqr_ge5": [float(k[k >= 5].quantile(.25)), float(k[k >= 5].quantile(.75))]}
        res[src] = {"label": SRC_LABEL[src], **out}
    # power sentence: detectable change (SD units) at the median district-year, d(k) = d(1)/sqrt(k)
    vg = load_json(MET / "vignette_numbers.json")
    k_s = res[RESNET]["survey_codes_as_submitted"]["clusters_per_district_year"]["median_ge5"]
    k_g = res[RESNET]["gadm41_time_stable"]["clusters_per_district_year"]["median_ge5"]
    d1s, d1d = vg["single_cluster_detectable_SD_sampling"], vg["single_cluster_detectable_SD_with_disp"]
    res["power_sentence"] = {
        "rule": "80% power, alpha 0.05 (src.robustness.run_power): detectable SD = single-cluster value / sqrt(k)",
        "survey_codes_as_submitted": {"median_clusters": k_s, "detectable_SD_sampling": round(d1s / np.sqrt(k_s), 3),
                                      "detectable_SD_with_disp": round(d1d / np.sqrt(k_s), 3)},
        "gadm41_time_stable": {"median_clusters": k_g, "detectable_SD_sampling": round(d1s / np.sqrt(k_g), 3),
                               "detectable_SD_with_disp": round(d1d / np.sqrt(k_g), 3),
                               "population": "all test-country district-years with >= 5 clusters (definition of the submitted 44)"}}
    # the districts the district-change result rests on: the held-out GADM test pairs of cr3
    gp = pd.read_parquet(MET / f"delta_admin_gadm_{RESNET}_test_pairs.parquet")
    hm = 2 / (1 / gp.k1 + 1 / gp.k2)                       # Var of a difference ~ 1/k1 + 1/k2
    uq = pd.concat([gp[["cname", "unit", "year1", "k1"]].set_axis(["c", "u", "y", "k"], axis=1),
                    gp[["cname", "unit", "year2", "k2"]].set_axis(["c", "u", "y", "k"], axis=1)]
                   ).drop_duplicates(["c", "u", "y"])
    res["power_sentence"]["gadm41_change_pairs"] = {
        "population": f"the {len(gp)} held-out district pairs behind the district-change result (cr3)",
        "median_clusters_per_pair_both_rounds_pooled": float(np.median(np.r_[gp.k1, gp.k2])),
        "median_clusters_unique_district_years": float(uq.k.median()),
        "median_effective_clusters_per_pair_harmonic": round(float(hm.median()), 1),
        "median_detectable_SD_sampling": round(float(np.median(d1s * np.sqrt((1 / gp.k1 + 1 / gp.k2) / 2))), 3),
        "median_detectable_SD_with_disp": round(float(np.median(d1d * np.sqrt((1 / gp.k1 + 1 / gp.k2) / 2))), 3),
        "note": ("a change is a difference of two district-years, so its noise scales with 1/k1 + 1/k2; "
                 "the per-pair detectable SD uses both rounds' cluster counts")}
    _write("cr13_district_fusion_gadm", res)


# --------------------------------------------------------------------------- #
# cr14  Gaussianity of the cluster mean (Supp. I.4) with the true Nigeria EA keys
# --------------------------------------------------------------------------- #
def _clt(hh, keys, col, n_list, min_N, replace, reps=20, seed=config.SEED):
    from scipy import stats
    rng = np.random.default_rng(seed)
    groups = [g[col].values for _, g in hh.groupby(keys) if len(g) >= min_N]
    rows = []
    for n in n_list:
        z = []
        for v in groups:
            N = len(v)
            if replace:
                s2 = v.var(ddof=0)
                if s2 <= 0:
                    continue
                m = rng.choice(v, (reps, n), replace=True).mean(1)
                z.append((m - v.mean()) / np.sqrt(s2 / n))
            else:
                if N <= n:
                    continue
                s2 = v.var(ddof=1)
                if s2 <= 0:
                    continue
                m = np.array([rng.choice(v, n, replace=False).mean() for _ in range(reps)])
                z.append((m - v.mean()) / np.sqrt(s2 * (1 / n - 1 / N)))
        z = np.concatenate(z)
        sw = rng.choice(z, min(len(z), 5000), replace=False)
        rows.append({"n": n, "n_groups": len(groups), "n_draws": int(len(z)),
                     "skew": round(float(stats.skew(z)), 3),
                     "excess_kurtosis": round(float(stats.kurtosis(z)), 3),
                     "shapiro_W_5000": round(float(stats.shapiro(sw).statistic), 4),
                     "coverage_nominal90_pct": round(100 * float((np.abs(z) <= 1.645).mean()), 1)})
    return rows


def _icc(hh, keys, col):
    g = hh.groupby(keys)[col]
    k, n = g.ngroups, len(hh)
    ni = g.size().values
    msb = float((ni * (g.mean().values - hh[col].mean()) ** 2).sum() / (k - 1))
    msw = float(((hh[col] - g.transform("mean")) ** 2).sum() / (n - k))
    n0 = (n - (ni ** 2).sum() / n) / (k - 1)
    return round((msb - msw) / (msb + (n0 - 1) * msw), 3)


def cr14() -> None:
    hh, meta = _ng_indices()
    true_k, merged_k = ["wave", "state", "lga", "ea"], ["wave", "ea"]
    sz_t = hh.groupby(true_k).size()
    sz_m = hh.groupby(merged_k).size()
    _write("cr14_clt_check_true_ea", {
        "question": "Was clt_check.json (Supp. I.4) computed with the corrected Nigeria EA keys?",
        "answer": ("No. It dates from the July LSMS run that keyed EAs by (wave, ea) only, which merges "
                   "different EAs sharing an EA number across LGAs. Its filter 'EAs with >= 20 households' "
                   "is only met by such merged groups: with the true key (wave, state, lga, ea) the panel "
                   "samples about 10 households per EA per wave. Recomputed below."),
        "household_index": "PC1 of the housing module (as in the paper), " + json.dumps(meta),
        "households_per_EA_wave": {
            "true_keys": {"n_EA_waves": int(len(sz_t)), "median": float(sz_t.median()), "max": int(sz_t.max()),
                          "share_ge_20": round(float((sz_t >= 20).mean()), 3)},
            "merged_keys_as_in_july": {"n_groups": int(len(sz_m)), "median": float(sz_m.median()),
                                       "max": int(sz_m.max()), "share_ge_20": round(float((sz_m >= 20).mean()), 3)}},
        "A_true_EAs_subsample_without_replacement": {
            "method": ("per true EA (>= 8 households): draws of n households without replacement, "
                       "z = (draw mean - EA mean) / sqrt(s2_EA (1/n - 1/N)), pooled; 20 draws per EA. "
                       "n is limited to < 10 because EAs hold about 10 households"),
            "results": _clt(hh, true_k, "pc1", (3, 5, 7), 8, replace=False)},
        "B_true_EAs_resampled_with_replacement": {
            "method": ("per true EA (>= 8 households): means of n draws WITH replacement from the EA's own "
                       "households, z = (mean - EA mean) / sqrt(s2_EA,pop / n), pooled; 20 draws per EA. "
                       "Tests the CLT for the real within-EA household distribution at DHS cluster sizes"),
            "results": _clt(hh, true_k, "pc1", (5, 10, 22), 8, replace=True)},
        "C_july_method_merged_keys_reproduction": {
            "method": "as July: groups keyed (wave, ea), >= 20 households, without replacement",
            "results": _clt(hh, merged_k, "pc1", (5, 10, 22), 20, replace=False),
            "july_values": {"coverage_pct": [89.7, 89.9, 91.1], "shapiro_W": [0.9985, 0.9995, 0.9985]}},
        "household_level_distribution": {"skew": round(float(hh.pc1.skew()), 3),
                                         "excess_kurtosis": round(float(hh.pc1.kurt()), 3)},
        "between_EA_ICC": {"true_keys": _icc(hh, true_k, "pc1"), "merged_keys": _icc(hh, merged_k, "pc1"),
                           "july_value": 0.637}})


# --------------------------------------------------------------------------- #
# cr15  numbers for the redrawn Fig. 3 (achieved r^2 vs reliability bound)
# --------------------------------------------------------------------------- #
def _boot_country(df, stat, rng, by="cname"):
    groups = {k: g for k, g in df.groupby(by)}
    keys = list(groups)
    return [stat(pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])) for _ in range(B)]


def cr15() -> None:
    from . import lsms_change as LC
    from .eb_fusion import fuse_level, revisit_validation
    disp = _disp()
    res = {"conventions": ("r^2 = squared Pearson correlation; country-clustered CI = resample countries with "
                           f"replacement, B={B}, percentile 95%; lambda = 1 - mean(var_a)/Var(y) on the same "
                           "test set; 'with_disp' adds sigma_disp^2 (x1 levels, x2 changes)")}

    # 1-2  level task, country-split test set
    def level(f):
        t = attach_true_var_a(pd.read_parquet(MET / f"{f}_preds.parquet"))
        t = t[t.split == "test"].copy()
        t["vd"] = t.urban.astype(str).str.upper().str[0].map(disp)
        rng = np.random.default_rng(config.SEED)
        bs = _boot_country(t, lambda g: _r2(g.y_true, g.y_pred), rng)
        v = float(t.y_true.var(ddof=0))
        return {"file": f"outputs/metrics/{f}_preds.parquet (split == test)", "n": int(len(t)),
                "n_countries": int(t.cname.nunique()), "r2": round(_r2(t.y_true, t.y_pred), 5),
                "r2_ci95_country": _ci(bs, nd=4),
                "lambda": round(1 - float(t.var_a_true.mean()) / v, 4),
                "lambda_with_disp": round(1 - float(t.var_a_true.mean() + t.vd.mean()) / v, 4)}
    res["1_level_resnet_sane"] = level(RESNET)
    res["2_level_sanef"] = level(SANEF)
    seeds = {s: _r2(*pd.read_parquet(MET / f"{SANEF}{s}_preds.parquet").query("split == 'test'")[["y_true", "y_pred"]].values.T)
             for s in ("", "_s1", "_s2")}
    res["2_level_sanef"]["seeds_r2"] = {(k or "seed42 (canonical)"): round(v, 4) for k, v in seeds.items()}
    res["2_level_sanef"]["three_seed_mean"] = round(float(np.mean(list(seeds.values()))), 4)
    res["2_level_sanef"]["three_seed_sd"] = round(float(np.std(list(seeds.values()), ddof=1)), 4)

    # 3  cluster change on the nn/time pairs (13,086 test pairs, as cr8)
    d = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet").query("split == 'test'").copy()
    s2g, grp = _s2_groups()
    u = d.urban.astype(str).str[0]
    s2 = u.map(lambda x: grp.get(x, s2g)).astype(float)
    d["va"], d["vd"] = s2 / d.n1 + s2 / d.n2, 2 * u.map(disp)
    for f, lab in ((SANEF, "sanef"), (RESNET, "resnet")):
        m = pd.read_parquet(MET / f"fusion_{f}_change.parquet").query("split == 'test'")
        d[f"dm_{lab}"] = m.set_index(["DHSID_EA1", "DHSID_EA2"]).dm.reindex(
            pd.MultiIndex.from_frame(d[["DHSID_EA1", "DHSID_EA2"]])).values
    v = float(d.y_true.var(ddof=0))
    lev_split = pd.read_parquet(MET / f"{SANEF}_preds.parquet").set_index("DHSID_EA").split
    d["held"] = (d.DHSID_EA1.map(lev_split) != "train") & (d.DHSID_EA2.map(lev_split) != "train")

    def chg(frame, col, what, src_file):
        vv = float(frame.y_true.var(ddof=0))
        rng = np.random.default_rng(config.SEED)
        bs = _boot_country(frame, lambda g: _r2(g.y_true, g[col]), rng)
        return {"predictor": what, "file": src_file, "n_pairs": int(frame[col].notna().sum()),
                "n_countries": int(frame.cname.nunique()), "r2": round(_r2(frame.y_true, frame[col]), 5),
                "r2_ci95_country": _ci(bs, nd=4), "lambda": round(1 - float(frame.va.mean()) / vv, 4),
                "lambda_with_disp": round(1 - float(frame.va.mean() + frame.vd.mean()) / vv, 4)}
    F_S = f"outputs/metrics/fusion_{SANEF}_change.parquet (dm, split == test)"
    F_R = f"outputs/metrics/fusion_{RESNET}_change.parquet (dm, split == test)"
    F_D = "outputs/metrics/delta_both_nn_time_preds.parquet (split == test)"
    h = d[d.held]
    tr = d[~d.held]
    res["3_cluster_change"] = {
        "pair_set": "nearest-neighbour/time test pairs (13,086; identical in all three files)",
        "A_all_13086_pairs": {
            "resnet_siamese_change_model": chg(d, "y_pred", "ResNet Siamese SANE change model (cr8, Table 2)", F_D),
            "sanef_difference_of_levels_DO_NOT_PLOT": chg(d, "dm_sanef", "SANE-F level, round 2 minus round 1", F_S),
            "resnet_difference_of_levels": chg(d, "dm_resnet", "ResNet SANE level, round 2 minus round 1", F_R),
            "why_not": ("60% of these pairs lie in level-TRAINING countries, where the level models were fitted "
                        "to the very labels being differenced; SANE-F's difference r^2 there is "
                        f"{_r2(tr.y_true, tr.dm_sanef):.3f} vs {_r2(h.y_true, h.dm_sanef):.3f} on held-out pairs. "
                        "No change-trained SANE-F model exists, so this protocol cannot be run cleanly for SANE-F.")},
        "B_heldout_country_pairs": {
            "definition": "both clusters in level val/test countries (out-of-sample for every level model)",
            "sanef_difference_of_levels": chg(h, "dm_sanef", "SANE-F level, round 2 minus round 1", F_S),
            "resnet_difference_of_levels": chg(h, "dm_resnet", "ResNet SANE level, round 2 minus round 1", F_R),
            "resnet_siamese_change_model": chg(h, "y_pred", "ResNet Siamese SANE change model", F_D)}}
    # the draft's '0.016' (October held-out ladder, nn 10 km, all years), now with a country-clustered CI
    from .correction_checks import _csplit
    nn = pd.read_parquet(OUT / "pairs_delta-nn.parquet")
    nh = nn[nn.cname.map(_csplit) != "train"].reset_index(drop=True)
    nh["y_true"] = nh.y2 - nh.y1
    for f, lab in ((SANEF, "dm_sanef"), (RESNET, "dm_resnet")):
        lp = pd.read_parquet(MET / f"{f}_preds.parquet").set_index("DHSID_EA").y_pred
        nh[lab] = lp.reindex(nh.DHSID_EA2).values - lp.reindex(nh.DHSID_EA1).values
    us = nh.urban.astype(str).str[0]
    s2n = us.map(lambda x: grp.get(x, s2g)).astype(float)
    nh["va"], nh["vd"] = s2n / nh.n1 + s2n / nh.n2, 2 * us.map(disp)
    res["3_cluster_change"]["C_draft_0016_protocol"] = {
        "definition": "held-out-country pairs, nearest neighbour within 10 km, all years (the draft's 0.016-0.029 range)",
        "sanef_difference_of_levels": chg(nh, "dm_sanef", "SANE-F level difference", "pairs_delta-nn.parquet + level preds"),
        "resnet_difference_of_levels": chg(nh, "dm_resnet", "ResNet SANE level difference", "pairs_delta-nn.parquet + level preds")}

    # 4  LSMS change task: exact values, same draws as cr5 (lsms_change.change_r2)
    pred = pd.read_parquet(MET / "lsms_level_preds.parquet")
    dd0 = LC.load_change()
    rng = np.random.default_rng(config.SEED)
    lsms = {}
    for src in sorted(pred.source.unique()):
        p = pred[pred.source == src].set_index("lsms_id").y_pred
        dd0["dp"] = p.reindex(dd0["lsms_id.y"]).values - p.reindex(dd0["lsms_id.x"]).values
        ok = dd0.dp.notna()
        keys = dd0[ok].ckey.unique()
        pos = dd0[ok].reset_index(drop=True).groupby("ckey").indices
        dd = dd0[ok].reset_index(drop=True)
        for y in LC.LABELS:
            r2 = float(np.corrcoef(dd[y], dd.dp)[0, 1] ** 2)
            bs = []
            for _ in range(LC.B):
                ix = np.concatenate([pos[k] for k in rng.choice(keys, len(keys), replace=True)])
                bs.append(np.corrcoef(dd[y].values[ix], dd.dp.values[ix])[0, 1] ** 2)
            if y == "index_of_diff":
                lsms[src] = {"n_labels": int(len(dd)), "n_clusters": int(len(keys)), "r2": float(f"{r2:.3g}"),
                             "r2_ci95_cluster_bootstrap": [float(f"{np.percentile(bs, 2.5):.3g}"),
                                                           float(f"{np.percentile(bs, 97.5):.3g}")]}
    if not (NUM / "cr5_sustainbench_lsms_change.json").exists():
        raise SystemExit("cr15 needs cr5 first: python -m src.lsms_change --r2")
    cr5 = load_json(NUM / "cr5_sustainbench_lsms_change.json")
    res["4_lsms_change_indexOfDiff"] = {
        "file": "outputs/metrics/lsms_level_preds.parquet + SustainBench lsms_asset_diff_indices.csv "
                "(same draws as cr5, B=2000 over LSMS clusters)",
        "resnet_sane": lsms[RESNET], "sanef": lsms[SANEF],
        "lambda_change_sampling_only": cr5["index_of_diff"]["lambda_change"],
        "lambda_change_ci95": cr5["index_of_diff"]["lambda_change_ci95"]}

    # 5  displacement for the LSMS panel: are coordinates fixed across waves?
    lv = LC.load_level()
    nco = lv.groupby("ckey")[["lat", "lon"]].nunique().max(axis=1)
    res["5_lsms_displacement"] = {
        "available": False,
        "clusters_with_one_coordinate_across_waves_pct": round(100 * float((nco == 1).mean()), 1),
        "note": ("No displacement-adjusted lambda for the LSMS panel. The labels re-interview the same "
                 "households, and each cluster keeps one (displaced) coordinate in every wave, so the DHS "
                 "term 2 sigma_disp^2 (two independently displaced locations) does not apply; the residual "
                 "effect (imagery taken at a fixed offset from the households) is not identifiable from these "
                 "data. Label the row sampling-only.")}

    # 6  s^2 = 1 fusion comparison (revisit validation, 13,378 pairs, src.eb_fusion code path)
    pairs = pd.read_parquet(OUT / "pairs_repeated.parquet")
    def gain(f, s2_one=False):
        df = fuse_level(pd.read_parquet(MET / f"{f}_preds.parquet"), f, "auto")
        if s2_one:
            va = 1.0 / df.n_hh.clip(lower=1).values
            df["y_fused"] = (df.tau2 / (df.tau2 + va)) * df.y_true + (1 - df.tau2 / (df.tau2 + va)) * df.y_pred
        return round(100 * revisit_validation(df)["gain_vs_raw_fused"], 2)
    one = "uq_both_fixed1_lr0.0002_wd0.01_ema_fbn"
    same = [f"uq_both_lr0.0002_wd0.01_ema_fbn_s{i}" for i in (1, 2, 3, 4)]
    g_same = [gain(f) for f in same]
    res["6_fusion_s2_comparison"] = {
        "s2_1_model_s2_1_in_weights": gain(one, s2_one=True),
        "s2_1_model_estimated_s2_in_weights": gain(one),
        "same_recipe_estimated_s2_model_4_seeds": {"gains": g_same, "mean": round(float(np.mean(g_same)), 2)},
        "resnet_sane_flagship_two_stage": gain(RESNET),
        "gls_source": gain("uq_both_gls_lr0.0002_wd0.01_ema_fbn"),
        "n_pairs": int(len(pairs))}

    # 7  s^2 estimate: which labels went in, and does it matter
    from .noise_model import attach_n
    lab = attach_n(pd.read_csv(config.LABELS_CSV).query(f"{config.TARGET}.notna()"), config.TARGET)
    tv = lab.cname.isin(config.TRAIN_COUNTRIES + config.VAL_COUNTRIES)
    f_all = fit_s2_within_strata(lab, config.TARGET, quiet=True)
    f_tv = fit_s2_within_strata(lab[tv], config.TARGET, quiet=True)
    est = load_json(OUT / "s2_estimates.json")
    r = f_tv["s2"] / est["s2_global"]
    lt = attach_true_var_a(pd.read_parquet(MET / f"{RESNET}_preds.parquet")).query("split == 'test'")
    from .noise_model import gap_decomposition
    lam_l = 1 - lt.var_a_true.mean() * r / lt.y_true.var(ddof=0)
    lam_c = 1 - d.va.mean() * r / v
    res["7_s2_sample"] = {
        "labels_with_target": int(len(lab)), "train_val_labels": int(tv.sum()),
        "fit_all_labels": {"n_clusters_in_strata": f_all["n_clusters"], "s2": round(f_all["s2"], 3),
                           "t": round(float(f_all["t"]), 2), "groups": {k: round(x, 2) for k, x in f_all["groups"].items()}},
        "fit_train_val_only": {"n_clusters_in_strata": f_tv["n_clusters"], "s2": round(f_tv["s2"], 3),
                               "t": round(float(f_tv["t"]), 2), "groups": {k: round(x, 2) for k, x in f_tv["groups"].items()}},
        "with_train_val_s2": {"lambda_level": round(float(lam_l), 4), "lambda_change_cluster": round(float(lam_c), 4),
                              "noise_share_of_gap_pct": round(100 * gap_decomposition(
                                  res["1_level_resnet_sane"]["r2"], float(lam_l),
                                  _r2(d.y_true, d.y_pred), float(lam_c))["noise_share_of_gap"], 1)},
        "training_used": "the same pooled estimate (outputs/s2_estimates.json, all labels) for every cluster"}
    _write("cr15_fig3_numbers", res)


ITEMS = {"cr1": cr1, "cr2": cr2, "cr3": cr3, "cr4": cr4, "cr6": cr6, "cr7": cr7, "cr8": cr8, "cr9": cr9, "cr10": cr10, "cr11": cr11, "cr12": cr12, "cr13": cr13, "cr14": cr14, "cr15": cr15}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="*", default=list(ITEMS))
    args = ap.parse_args()
    for k in args.items:
        log.info("=== %s ===", k)
        ITEMS[k]()


if __name__ == "__main__":
    main()
