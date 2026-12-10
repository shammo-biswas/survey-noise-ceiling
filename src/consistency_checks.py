"""Consistency checks on the reported numbers, keyed by check ID.

Reads existing predictions/artifacts only (no training) and writes
outputs/metrics/consistency_checks.json.

    python -m src.consistency_checks
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .change_admin import attach_true_var_a
from .eb_fusion import fuse_level
from .fh_baseline import build_fh
from .noise_model import attach_n
from .utils import get_logger, load_json, save_json

log = get_logger()
MET = config.METRICS_DIR
OUT = config.OUTPUT_DIR
B = 3000
Z = 2.8016                       # z_{0.975} + z_{0.80}
FLAG, SANEF = "uq_both_2stage", "hybridsane_both_flag_2stage"


def _r2(y, p):
    return float(np.corrcoef(y, p)[0, 1] ** 2)


def _held(c):
    return config.COUNTRY_TO_SPLIT.get(c, "none") in ("val", "test")


def _disp():
    j = pd.read_csv(MET / "robust_jitter.csv").set_index("group")["sigma_disp2_bound"]
    return {"U": float(j["urban"]), "R": float(j["rural"])}


def _s2g():
    return load_json(OUT / "s2_estimates.json")["groups"]


def _pair_noise(p):
    s2 = p.urban.str[0].map(_s2g())
    return s2 / p.n1 + s2 / p.n2, 2 * p.urban.str[0].map(_disp())


# --------------------------------------------------------------------------- #
# C1  displacement-folded cluster-change ceiling and the E.4 displacement term
# --------------------------------------------------------------------------- #
def c1() -> dict:
    t = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet")
    t = t[t.split == "test"]
    va, dd = _pair_noise(t)
    vy = float(t.y_true.var())
    rep = pd.read_parquet(OUT / "pairs_repeated.parquet")
    va5, dd5 = _pair_noise(rep)
    vy5 = float((rep.y2 - rep.y1).var())
    return {"pairs": "delta_both_nn_time test (13,086; the pair set behind Table 2)",
            "var_dy": round(vy, 4), "sampling": round(float(va.mean()), 4),
            "disp_change_2x": round(float(dd.mean()), 4),
            "urban_share": round(float((t.urban.str[0] == "U").mean()), 3),
            "lambda_fold": round(1 - float(va.mean() + dd.mean()) / vy, 4),
            "components_sum_with_2omega2": round(float(va.mean() + dd.mean()) + 0.484, 3),
            "on_2_5km_pairs": {"var_dy": round(vy5, 4), "sampling": round(float(va5.mean()), 4),
                               "disp_change_2x": round(float(dd5.mean()), 4),
                               "lambda": round(1 - float(va5.mean()) / vy5, 4),
                               "lambda_fold": round(1 - float(va5.mean() + dd5.mean()) / vy5, 4)}}


# --------------------------------------------------------------------------- #
# C2  level-error vs true-change variance; cross-round error correlation
# --------------------------------------------------------------------------- #
def c2() -> dict:
    out = {}
    for src in (FLAG, SANEF):
        d = attach_true_var_a(pd.read_parquet(MET / f"{src}_preds.parquet"))
        te = d[d.split == "test"]
        resid = float((te.y_true - te.y_pred).var())
        out[f"a_{src}"] = {"var_resid": round(resid, 3),
                           "mean_var_a": round(float(te.var_a_true.mean()), 3),
                           "latent_model_error": round(resid - float(te.var_a_true.mean()), 3)}
    t = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet")
    t = t[t.split == "test"]
    va, dd = _pair_noise(t)
    vy = float(t.y_true.var())
    out["b_true_change_13086"] = {"var_dy": round(vy, 3), "minus_sampling": round(float(va.mean()), 3),
                                  "minus_disp": round(float(dd.mean()), 3),
                                  "true_change": round(vy - float(va.mean() + dd.mean()), 3),
                                  "share": round(1 - float(va.mean() + dd.mean()) / vy, 3)}
    rep = pd.read_parquet(OUT / "pairs_repeated.parquet")
    for name, p in (("held_out_2_5km", rep[rep.cname.map(_held)]),):
        va_p, _ = _pair_noise(p)
        for src in (FLAG, SANEF):
            f = attach_true_var_a(pd.read_parquet(MET / f"{src}_preds.parquet")).set_index("DHSID_EA")
            m1 = f.y_pred.reindex(p.DHSID_EA1).values
            m2 = f.y_pred.reindex(p.DHSID_EA2).values
            v1 = f.var_a_true.reindex(p.DHSID_EA1).values
            v2 = f.var_a_true.reindex(p.DHSID_EA2).values
            e1, e2 = p.y1.values - m1, p.y2.values - m2
            cov = float(np.cov(e1, e2)[0, 1])
            dy, dp = (p.y2 - p.y1).values, m2 - m1
            diff_err = float(np.var(dp - dy))
            out[f"c_{name}_{src}"] = {
                "n_pairs": int(len(p)),
                "corr_e1_e2_observed": round(float(np.corrcoef(e1, e2)[0, 1]), 3),
                "corr_latent_model_errors": round(cov / np.sqrt((e1.var() - v1.mean())
                                                                 * (e2.var() - v2.mean())), 3),
                "var_differenced_error_minus_sampling": round(diff_err - float(va_p.mean()), 3),
                "var_dy": round(float(dy.var()), 3),
                "var_pred_change": round(float(dp.var()), 3),
                "r2_change": round(_r2(dy, dp), 4)}
    return out


# --------------------------------------------------------------------------- #
# C3 / S3  Nigeria panel with proper EA keys and the cross-wave covariance
# --------------------------------------------------------------------------- #
def c3() -> dict:
    from . import lsms_validate as L
    shipped = load_json(MET / "lsms_validation.json")
    hh = L.build_index().drop(columns=["ea"])
    keys = pd.read_csv(L.LSMS_DIR / L.HOUSING, low_memory=False)[
        ["wave", "hhid", "state", "lga", "ea"]].drop_duplicates(["wave", "hhid"])
    hh = hh.merge(keys, on=["wave", "hhid"], how="left")
    hh["EA"] = hh.state.astype(str) + "_" + hh.lga.astype(str) + "_" + hh.ea.astype(str)
    hh = hh[hh.wave.isin([1, 2])]
    merged = hh.assign(EA_shipped=hh.ea).groupby(["wave", "EA_shipped"]).size()
    rows = []
    for ea, g in hh.groupby("EA"):
        w1, w2 = g[g.wave == 1], g[g.wave == 2]
        if len(w1) < 3 or len(w2) < 3:
            continue
        m = w1.merge(w2, on="hhid", suffixes=("1", "2"))
        c12 = (float(np.cov(m.w_index1, m.w_index2)[0, 1]) if len(m) >= 3 else 0.0)
        n1, n2 = len(w1), len(w2)
        rows.append({"d": w2.w_index.mean() - w1.w_index.mean(),
                     "s1": w1.w_index.var(ddof=1), "s2": w2.w_index.var(ddof=1),
                     "n1": n1, "n2": n2, "m": len(m), "c12": c12})
    e = pd.DataFrame(rows)
    tot = float(e.d.var(ddof=0))
    indep = float((e.s1 / e.n1 + e.s2 / e.n2).mean())
    panel = float((e.s1 / e.n1 + e.s2 / e.n2 - 2 * e.m * e.c12 / (e.n1 * e.n2)).mean())
    pairs = hh.pivot_table(index=["EA", "hhid"], columns="wave", values="w_index").dropna()
    return {
        "shipped_V2": shipped.get("V2_true_panel_change"),
        "shipped_ea_key_problem": {
            "groups_by_wave_ea": int(len(merged)), "max_households_shipped_key": int(merged.max()),
            "groups_with_20plus_households_shipped_key": int((merged >= 20).sum()),
            "max_households_true_EA": int(hh.groupby(["wave", "EA"]).size().max())},
        "panel_EAs": int(len(e)), "var_change_total": round(tot, 4),
        "mean_c12": round(float(e.c12.mean()), 4),
        "mean_s2_wave1": round(float(e.s1.mean()), 4), "mean_s2_wave2": round(float(e.s2.mean()), 4),
        "hh_corr_wave1_wave2": round(float(np.corrcoef(pairs[1], pairs[2])[0, 1]), 3),
        "share_wave2_hh_also_in_wave1": round(float((e.m / e.n2).mean()), 3),
        "sampling_share_independent_pct": round(100 * indep / tot, 1),
        "sampling_share_panel_pct": round(100 * panel / tot, 1),
        "real_change_share_panel_pct": round(100 * (1 - panel / tot), 1),
        "true_within_EA_s2": round(float(np.average(
            hh.groupby(["wave", "EA"]).w_index.var(ddof=1).dropna(),
            weights=hh.groupby(["wave", "EA"]).size()[hh.groupby(["wave", "EA"]).w_index.var(ddof=1).notna()])), 3)}


# --------------------------------------------------------------------------- #
# C4 / P2  Table 2 corrected values; district units and CI
# --------------------------------------------------------------------------- #
def c4_p2(idx, rng) -> dict:
    c = load_json(MET / "ceilings_canonical.json")
    a = pd.read_parquet(MET / "delta_admin_difflevels_preds.parquet")
    b = pd.read_parquet(MET / "delta_admin_resnet_difflevels_preds.parquet")
    t = b[b.split == "test"].copy()
    cen = idx.groupby(["cname", "adm1dhs", "year"])[["lat", "lon"]].mean()
    c1 = cen.reindex(pd.MultiIndex.from_arrays([t.cname, t.adm1dhs, t.year1])).values
    c2_ = cen.reindex(pd.MultiIndex.from_arrays([t.cname, t.adm1dhs, t.year2])).values
    lat1, lon1, lat2, lon2 = map(np.radians, (c1[:, 0], c1[:, 1], c2_[:, 0], c2_[:, 1]))
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    t["shift_km"] = 6371 * 2 * np.arcsin(np.sqrt(h))
    keep = t[t.shift_km <= 100]
    groups = {k: g for k, g in keep.groupby("cname")}
    boots = []
    for _ in range(B):
        take = rng.choice(list(groups), len(groups), replace=True)
        g = pd.concat([groups[k] for k in take])
        boots.append(_r2(g.y_true, g.y_pred))
    lam_keep = 1 - keep.var_a.mean() / keep.y_true.var()
    return {"table2": {k: {"r2": round(c[k]["r2"], 4), "lambda": round(c[k]["lambda"], 4),
                           "r2_corrected": round(c[k]["r2_corrected"], 4), "n": c[k]["n"]}
                       for k in ("level", "change_cluster", "change_district")},
            "district_source_identical_to_resnet_tagged": bool(
                np.allclose(a.sort_values("DHSID_EA").y_pred.values,
                            b.sort_values("DHSID_EA").y_pred.values)),
            "shipped_ci": load_json(MET / "reviewer_stats.json")["clustered_ci"]
            .get("district_change", None),
            "time_stable_units": {"n_kept": int(len(keep)), "n_dropped_shift_gt_100km": int((t.shift_km > 100).sum()),
                                  "r2": round(_r2(keep.y_true, keep.y_pred), 3),
                                  "lambda": round(float(lam_keep), 3),
                                  "country_ci95": [round(float(q), 3) for q in np.percentile(boots, [2.5, 97.5])]}}


# --------------------------------------------------------------------------- #
# F1 / F2 / F3  fusion: identical pairs, paired FH test, held-out countries
# --------------------------------------------------------------------------- #
def fusion(rng) -> dict:
    pairs = pd.read_parquet(OUT / "pairs_repeated.parquet")
    tgt = pairs.y2.values
    lab = pd.read_csv(config.LABELS_CSV)
    fh = build_fh(attach_n(lab[lab[config.TARGET].notna()].copy())).set_index("DHSID_EA")
    j = fh.reindex(pairs.DHSID_EA1.values)
    se = {"raw": (j[config.TARGET].values - tgt) ** 2, "fh": (j.y_fh.values - tgt) ** 2}
    for src in (FLAG, SANEF):
        f = fuse_level(pd.read_parquet(MET / f"{src}_preds.parquet"), src, "auto")
        se[src] = (f.set_index("DHSID_EA").y_fused.reindex(pairs.DHSID_EA1.values).values - tgt) ** 2
    shipped = {s: load_json(MET / f"fusion_{s}_level_metrics.json")["revisit"] for s in (FLAG, SANEF)}
    fhj = load_json(MET / "fh_baseline.json")
    out = {"F1": {"n_pairs": {"fh": fhj["n_pairs"], **{s: shipped[s]["n_pairs"] for s in shipped}},
                  "raw_mse": {"fh": round(fhj["mse"]["raw"], 6),
                              **{s: round(shipped[s]["mse"]["raw"], 6) for s in shipped}}}}
    sets = {"all": np.ones(len(pairs), bool), "held_out": pairs.cname.map(_held).values}
    cs = pairs.cname.values
    for name, m in sets.items():
        ctry = np.unique(cs[m])
        sums = {k: pd.Series(v[m]).groupby(cs[m]).sum().reindex(ctry).values for k, v in se.items()}
        cnt = pd.Series(np.ones(m.sum())).groupby(cs[m]).sum().reindex(ctry).values
        res = {"n_pairs": int(m.sum()), "n_countries": int(len(ctry))}
        for src in (FLAG, SANEF):
            point = 100 * (sums["fh"].sum() - sums[src].sum()) / sums["raw"].sum()
            bs = []
            for _ in range(B):
                i = rng.integers(0, len(ctry), len(ctry))
                bs.append(100 * (sums["fh"][i].sum() - sums[src][i].sum()) / sums["raw"][i].sum())
            res[src] = {"increment_pts_over_FH": round(float(point), 2),
                        "ci95": [round(float(q), 2) for q in np.percentile(bs, [2.5, 97.5])],
                        "p_gt_0": round(float(np.mean(np.array(bs) > 0)), 4),
                        "mse_fh_minus_fused": round(float((sums["fh"].sum() - sums[src].sum())
                                                          / cnt.sum()), 4)}
        out[f"F2_{name}"] = res
    split = pairs.cname.map(lambda c: config.COUNTRY_TO_SPLIT.get(c, "none")).values
    f3 = {"predictions_used": {FLAG: f"outputs/metrics/{FLAG}_preds.parquet",
                               SANEF: f"outputs/metrics/{SANEF}_preds.parquet"},
          "round1_in_sample_for_train_countries": True}
    for name, m in (("train", split == "train"), ("val", split == "val"),
                    ("test", split == "test"), ("val+test", np.isin(split, ["val", "test"]))):
        f3[name] = {"n_pairs": int(m.sum()),
                    **{k: round(100 * (1 - se[k][m].mean() / se["raw"][m].mean()), 1)
                       for k in ("fh", FLAG, SANEF)}}
    out["F3"] = f3
    return out


# --------------------------------------------------------------------------- #
# S1 / S2  within-stratum n: concentration, association with wealth, robustness
# --------------------------------------------------------------------------- #
def _strata(df):
    d = df.copy()
    d["stratum"] = (d.cname + "|" + d.urban.str[0] + "|" + d.year.astype(str)
                    + "|" + d.adm1dhs.astype(str))
    return d[d.groupby("stratum").asset_index.transform("size") >= 8].copy()


def _slope(d, by="stratum", controls=()):
    d = d.copy()
    d["x"] = 1 / d.n_asset
    d["d2"] = (d.asset_index - d.groupby(by).asset_index.transform("mean")) ** 2
    cols = ["x", "d2", *controls]
    w = d[cols] - d.groupby(by)[cols].transform("mean")
    X = w[["x", *controls]].values
    beta = np.linalg.lstsq(X, w["d2"].values, rcond=None)[0]
    return float(beta[0])


def s1_s2(idx) -> dict:
    d = _strata(idx[idx.asset_index.notna()])
    mode = d.groupby("stratum").n_asset.transform(lambda s: s.mode().iloc[0])
    dev = (d.n_asset - mode).abs()
    iqr = d.groupby("stratum").n_asset.agg(lambda s: s.quantile(.75) - s.quantile(.25))
    xw = 1 / d.n_asset - d.groupby("stratum").n_asset.transform(lambda s: (1 / s).mean())
    s1 = {"n_column": "n_asset = households contributing to the cluster asset index",
          "median_n": float(d.n_asset.median()),
          "median_within_stratum_IQR": float(iqr.median()),
          "mean_within_stratum_IQR": round(float(iqr.mean()), 2),
          "share_within_3_of_stratum_mode": round(float((dev <= 3).mean()), 3),
          "share_exactly_mode": round(float((dev == 0).mean()), 3),
          "share_of_identifying_weight_from_CO_EG": round(float(
              (xw[d.cname.isin(["CO", "EG"])] ** 2).sum() / (xw ** 2).sum()), 3),
          "share_within_3_excluding_CO_EG": round(float((dev[~d.cname.isin(["CO", "EG"])] <= 3).mean()), 3)}
    sat = pd.read_parquet(MET / f"{FLAG}_preds.parquet")[["DHSID_EA", "y_pred"]]
    d = d.merge(sat, on="DHSID_EA", how="left")
    dm = lambda c: d[c] - d.groupby("stratum")[c].transform("mean")
    d["absdev"] = (d.asset_index - d.groupby("stratum").asset_index.transform("mean")).abs()
    s2 = {"corr_n_y_within": round(float(np.corrcoef(dm("n_asset"), dm("asset_index"))[0, 1]), 3),
          "corr_n_absdev_within": round(float(np.corrcoef(dm("n_asset"), dm("absdev"))[0, 1]), 3),
          "corr_n_satellite_wealth_within": round(float(np.corrcoef(dm("n_asset"), dm("y_pred"))[0, 1]), 3)}
    for u in ("U", "R"):
        g = d[d.urban.str[0] == u]
        dmg = lambda c: g[c] - g.groupby("stratum")[c].transform("mean")
        s2[f"corr_n_y_within_{u}"] = round(float(np.corrcoef(dmg("n_asset"), dmg("asset_index"))[0, 1]), 3)
    s2["s2_base"] = round(_slope(d), 3)
    d["sat_terc"] = d.groupby("stratum").y_pred.transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    d["sub"] = d.stratum + "|" + d.sat_terc.astype(str)
    sub = d[d.groupby("sub").asset_index.transform("size") >= 8]
    s2["i_strata_x_satellite_wealth_tercile"] = round(_slope(sub, by="sub"), 3)
    d["m"], d["m2"] = d.y_pred, d.y_pred ** 2
    s2["ii_controls_satellite_wealth_and_square"] = round(_slope(d, controls=("m", "m2")), 3)
    near = d[dev.values <= 3]
    near = near[near.groupby("stratum").asset_index.transform("size") >= 8]
    s2["iii_n_within_3_of_mode"] = round(_slope(near), 3)
    s2["note"] = ("controls use satellite-predicted wealth: controlling for the label y "
                  "itself is mechanical because d^2 is a function of y")
    return {"S1": s1, "S2": s2}


# --------------------------------------------------------------------------- #
# A2  change aggregation: geographic (district) vs random (country) pooling
# --------------------------------------------------------------------------- #
def a2(idx, rng) -> dict:
    pairs = pd.read_parquet(OUT / "pairs_repeated.parquet")
    pairs = pairs[pairs.cname.map(_held)].reset_index(drop=True)
    pairs = pairs.merge(idx[["DHSID_EA", "adm1dhs"]].rename(columns={"DHSID_EA": "DHSID_EA1"}),
                        on="DHSID_EA1", how="left")
    va, _ = _pair_noise(pairs)
    pairs["va"] = va.values
    pairs["dy"] = pairs.y2 - pairs.y1
    out = {"pairs": "held-out-country pairs, 2/5 km (pairs_repeated)", "n_pairs": int(len(pairs))}
    for src in (FLAG, SANEF):
        f = pd.read_parquet(MET / f"{src}_preds.parquet").set_index("DHSID_EA").y_pred
        pairs["dp"] = f.reindex(pairs.DHSID_EA2).values - f.reindex(pairs.DHSID_EA1).values
        geo = {k: g.index.values for k, g in pairs.groupby(["cname", "adm1dhs", "year1", "year2"])}
        rnd = {k: g.index.values for k, g in pairs.groupby(["cname", "year1", "year2"])}
        rows = []
        for k in (1, 2, 4, 8, 16, 32):
            units = [(key, ix) for key, ix in geo.items() if len(ix) >= k]
            if len(units) < 15:
                rows.append({"k": k, "units": len(units)})
                continue
            acc = {"geo": [], "random": []}
            for _ in range(20):
                for mode in ("geo", "random"):
                    yt, yp, nv = [], [], []
                    for key, ix in units:
                        pool = ix if mode == "geo" else rnd[(key[0], key[2], key[3])]
                        take = rng.choice(pool, k, replace=False)
                        yt.append(pairs.dy.values[take].mean())
                        yp.append(pairs.dp.values[take].mean())
                        nv.append(pairs.va.values[take].mean() / k)
                    yt, yp = np.array(yt), np.array(yp)
                    lam = 1 - np.mean(nv) / yt.var()
                    acc[mode].append((_r2(yt, yp), lam))
            g, r = np.mean(acc["geo"], 0), np.mean(acc["random"], 0)
            rows.append({"k": k, "units": len(units),
                         "geo_r2": round(g[0], 3), "geo_lambda": round(g[1], 3),
                         "geo_r2_corrected": round(g[0] / g[1], 3),
                         "random_r2": round(r[0], 3), "random_lambda": round(r[1], 3),
                         "random_r2_corrected": round(r[0] / r[1], 3)})
        out[src] = rows
    return out


# --------------------------------------------------------------------------- #
# I2 / I3  change-interval coverage (raw?) and sensor-era diagnostics
# --------------------------------------------------------------------------- #
def i2_i3() -> dict:
    um = load_json(MET / "delta_both_nn_time_uq_metrics.json")
    rec = pd.read_csv(MET / "recalibration_table.csv")
    t = pd.read_parquet(MET / "delta_both_nn_time_preds.parquet")
    t = t[t.split == "test"].copy()
    z = 1.6449
    t["cov"] = np.abs(t.y_true - t.y_pred) <= z * np.sqrt(t.var_tot)
    t["nll"] = 0.5 * np.log(2 * np.pi * t.var_tot) + (t.y_true - t.y_pred) ** 2 / (2 * t.var_tot)
    t["cross"] = (t.year1 <= 2011) & (t.year2 >= 2012)
    era = {}
    for name, g in (("cross_era", t[t.cross]), ("same_era", t[~t.cross])):
        era[name] = {"n": int(len(g)), "r2": round(_r2(g.y_true, g.y_pred), 4),
                     "nll": round(float(g.nll.mean()), 3), "cov90": round(float(g["cov"].mean()), 3)}
    rep = pd.read_parquet(OUT / "pairs_repeated.parquet")
    rep = rep[rep.cname.map(_held)]
    cross = ((rep.year1 <= 2011) & (rep.year2 >= 2012)).values
    dl = {}
    for src in (FLAG, SANEF):
        f = pd.read_parquet(MET / f"{src}_preds.parquet").set_index("DHSID_EA").y_pred
        dp = f.reindex(rep.DHSID_EA2).values - f.reindex(rep.DHSID_EA1).values
        dy = (rep.y2 - rep.y1).values
        dl[src] = {"cross_era": round(_r2(dy[cross], dp[cross]), 4), "n_cross": int(cross.sum()),
                   "same_era": round(_r2(dy[~cross], dp[~cross]), 4), "n_same": int((~cross).sum())}
    lv = pd.read_parquet(MET / f"{FLAG}_preds.parquet")
    lv = lv[lv.split == "test"]
    return {"I2": {"shipped_test_cov90": um["splits"]["test"]["coverage90"],
                   "raw": True,
                   "delta_models_in_recalibration_table": bool(rec.iloc[:, 0].astype(str)
                                                               .str.contains("delta").any())},
            "I3": {"siamese_by_era": era, "difflevels_heldout_2_5km": dl,
                   "level_var_e_by_era": {
                       "DMSP_le_2011": round(float(lv[lv.year <= 2011].var_e.mean()), 3),
                       "VIIRS_ge_2012": round(float(lv[lv.year >= 2012].var_e.mean()), 3)}}}


# --------------------------------------------------------------------------- #
# P1  Eq. 8 at nbar = 22 and 100, with and without displacement
# --------------------------------------------------------------------------- #
def p1() -> dict:
    s2 = load_json(OUT / "s2_estimates.json")["s2_global"]
    dsp = _disp()
    disp = (dsp["U"] + dsp["R"]) / 2
    sd = 0.936
    out = {"sigma_disp2_used_by_power_code": round(disp, 4),
           "note": "unweighted mean of urban/rural bounds; Table 12's 0.1997 is the test-split cluster-weighted mean"}
    for nbar in (22, 100):
        for name, dd in (("undisplaced", 0.0), ("displaced", disp)):
            k = (Z / (0.2 * sd)) ** 2 * 2 * (config.DEFF * s2 / nbar + dd)
            out[f"n{nbar}_{name}"] = {"k_unrounded": round(float(k), 1), "k": int(np.ceil(k))}
    return out


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    idx = pd.read_parquet(config.INDEX_PARQUET)
    res = {"C1": c1(), "C2": c2(), "C3": c3(), "C4_P2": c4_p2(idx, rng),
           **fusion(rng), **s1_s2(idx), "A2": a2(idx, rng), **i2_i3(), "P1": p1()}
    save_json(res, MET / "consistency_checks.json")
    log.info("wrote %s", MET / "consistency_checks.json")


if __name__ == "__main__":
    main()
