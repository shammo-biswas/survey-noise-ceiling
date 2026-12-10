"""Robustness checks and corrections of reported numbers (conformal coverage,
fixed-s^2 fusion and related quantities).

Labels/predictions only (no GPU, no imagery). Reads existing artifacts and
writes outputs/metrics/correction_checks.json; nothing else is touched.

    python -m src.correction_checks
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .change_admin import attach_true_var_a
from .eb_fusion import fuse_level
from .fh_baseline import build_fh
from .noise_model import attach_n, fit_s2_within_strata
from .utils import get_logger, load_json, save_json

log = get_logger()
MET = config.METRICS_DIR
B = 4000


def _r2(y, p):
    return float(np.corrcoef(y, p)[0, 1] ** 2)


def _csplit(c):
    return config.COUNTRY_TO_SPLIT.get(c, "none")


def _within_terms(df, y, n):
    """Within-stratum (country x urban x year x admin1) terms of Eq. (3)."""
    d = df.copy()
    d["stratum"] = (d["cname"] + "|" + d["urban"].str[0] + "|"
                    + d["year"].astype(str) + "|" + d["adm1dhs"].astype(str))
    d = d[d.groupby("stratum")[y].transform("size") >= 8].copy()
    d["xw"] = 1 / d[n] - d.groupby("stratum")[n].transform(lambda s: (1 / s).mean())
    d["d2"] = (d[y] - d.groupby("stratum")[y].transform("mean")) ** 2
    d["d2w"] = d["d2"] - d.groupby("stratum")["d2"].transform("mean")
    d["xy"], d["xx"] = d["xw"] * d["d2w"], d["xw"] ** 2
    return d


def _boot_ratio(tab, rng):
    v = tab[["xy", "xx"]].values
    out = []
    for _ in range(B):
        s = v[rng.integers(0, len(v), len(v))].sum(0)
        out.append(s[0] / s[1])
    return [round(float(q), 3) for q in np.percentile(out, [2.5, 50, 97.5])]


# --------------------------------------------------------------------------- #
# 1. identification of s^2: who supplies the 1/n variation, clustered SEs
# --------------------------------------------------------------------------- #
def s2_identification(idx, rng) -> dict:
    d = _within_terms(idx[idx[config.TARGET].notna()], config.TARGET, "n_asset")
    slope = d["xy"].sum() / d["xx"].sum()
    e = d["d2w"] - slope * d["xw"]
    se = {}
    for unit in ("stratum", "cname"):
        g = (d["xw"] * e).groupby(d[unit]).sum()
        se[unit] = float(np.sqrt((g ** 2).sum()) / d["xx"].sum())
    w = d.groupby("cname")["xx"].sum()
    loco = {c: fit_s2_within_strata(idx[idx.cname != c], quiet=True)["s2"]
            for c in sorted(idx.cname.unique())}
    by_split = {s: round(fit_s2_within_strata(idx[idx.split == s], quiet=True)["s2"], 3)
                for s in ("train", "val", "test")}
    excl = d[~d.cname.isin(["CO", "EG"])]
    return {
        "s2": round(float(slope), 3),
        "t_ols_paper": round(float(slope / np.sqrt((e ** 2).sum() / d["xx"].sum()
                                                   / (len(d) - d["stratum"].nunique()))), 2),
        "t_stratum_clustered": round(float(slope / se["stratum"]), 2),
        "t_country_clustered": round(float(slope / se["cname"]), 2),
        "ci_stratum_bootstrap": _boot_ratio(d.groupby("stratum")[["xy", "xx"]].sum(), rng),
        "ci_country_bootstrap": _boot_ratio(d.groupby("cname")[["xy", "xx"]].sum(), rng),
        "weight_share_top5": (w / w.sum()).sort_values(ascending=False).head(5).round(3).to_dict(),
        "loco_range": [round(min(loco.values()), 3), round(max(loco.values()), 3)],
        "loco_extremes": {k: round(v, 3) for k, v in loco.items()
                          if v in (min(loco.values()), max(loco.values()))},
        "s2_excluding_CO_EG": round(float(excl["xy"].sum() / excl["xx"].sum()), 3),
        "s2_by_split": by_split,
    }


# --------------------------------------------------------------------------- #
# 2. estimator recovery on a DHS target with KNOWN within-cluster variance
# --------------------------------------------------------------------------- #
def binary_recovery() -> dict:
    """Under-5 mortality is k/n x 1000 with integer k, so each cluster's
    within-cluster variance is exactly n/(n-1) p(1-p) -- a public-data truth."""
    lab = pd.read_csv(config.LABELS_CSV)
    d = lab[lab.under5_mort.notna() & (lab.n_under5_mort >= 2)].copy()
    d["p"] = d.under5_mort / 1000.0
    d["s2_true"] = d.n_under5_mort / (d.n_under5_mort - 1) * d.p * (1 - d.p)
    out = {}
    for name, g in [("all", d), ("rural", d[d.urban == "R"]), ("urban", d[d.urban == "U"])]:
        w = _within_terms(g, "p", "n_under5_mort")
        est = w["xy"].sum() / w["xx"].sum()
        truth = (w["xx"] * w["s2_true"]).sum() / w["xx"].sum()
        out[name] = {"estimate": round(float(est), 5), "truth": round(float(truth), 5),
                     "ratio": round(float(est / truth), 3), "clusters": int(len(w))}
    return out


# --------------------------------------------------------------------------- #
# 3. gap decomposition: path dependence of the noise share (Eq. 5)
# --------------------------------------------------------------------------- #
def gap_orderings(pairs5) -> dict:
    c = load_json(MET / "ceilings_canonical.json")
    rl, ll = c["level"]["r2"], c["level"]["lambda"]
    rd, ld = c["change_cluster"]["r2"], c["change_cluster"]["lambda"]

    def shares(lam_d):
        a, b, gap = rl / ll, rd / lam_d, rl - rd
        paper, reverse = a * (ll - lam_d) / gap, b * (ll - lam_d) / gap
        return {"paper_order": round(100 * paper, 1), "reverse_order": round(100 * reverse, 2),
                "shapley": round(50 * (paper + reverse), 1)}

    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")["groups"]
    s2 = pairs5.urban.str[0].map(est)
    lam5 = 1 - (s2 / pairs5.n1 + s2 / pairs5.n2).mean() / (pairs5.y2 - pairs5.y1).var()
    return {"canonical_lambda_change": round(ld, 3), "shares_canonical": shares(ld),
            "band": {b["band"]: shares(b["ceiling_change_cluster"]) for b in c["s2_band"]},
            "lambda_change_on_2_5km_pairs": round(float(lam5), 3),
            "shares_on_2_5km_pairs": shares(lam5)}


# --------------------------------------------------------------------------- #
# 4. aggregation curve: label-noise vs model-error share of the r^2 gain
# --------------------------------------------------------------------------- #
def aggregation_split(idx, rng) -> list[dict]:
    df = pd.read_parquet(MET / "uq_both_2stage_preds.parquet")
    df = attach_true_var_a(df.merge(idx[["DHSID_EA", "adm1dhs"]], on="DHSID_EA", how="left"))
    groups = [g for _, g in df[df.split == "test"].groupby(["cname", "adm1dhs", "year"])
              if len(g) >= 16]
    rows = []
    for k in (1, 2, 4, 8, 16):
        acc = []
        for _ in range(10):
            yt, yp, va = [], [], []
            for g in groups:
                t = g.sample(k, random_state=int(rng.integers(1e9)))
                yt.append(t.y_true.mean()); yp.append(t.y_pred.mean())
                va.append(t.var_a_true.mean() / k)
            yt, yp, va = map(np.array, (yt, yp, va))
            acc.append((_r2(yt, yp), va.mean(), (yt - yp).var()))
        r2, noise, resid = np.mean(acc, 0)
        rows.append({"k": k, "r2": round(r2, 3), "label_noise_var": round(noise, 3),
                     "model_error_var": round(resid - noise, 3)})
    return rows


# --------------------------------------------------------------------------- #
# 5. fusion revisit gain by the COUNTRY split of the pair (in-sample priors?)
# --------------------------------------------------------------------------- #
def fusion_by_split(pairs5) -> dict:
    cs = pairs5.cname.map(_csplit)
    masks = {"train": cs == "train", "val+test": cs.isin(["val", "test"]),
             "test": cs == "test", "all": cs.notna()}
    tgt = pairs5.y2.values
    out = {"n_pairs": {k: int(m.sum()) for k, m in masks.items()}}

    def gains(est, raw):
        return {k: round(100 * (1 - np.mean((est[m] - tgt[m]) ** 2)
                                / np.mean((raw[m] - tgt[m]) ** 2)), 1)
                for k, m in ((k, m.values) for k, m in masks.items())}

    for src in ("uq_both_2stage", "hybridsane_both_flag_2stage",
                "uq_both_gls_lr0.0002_wd0.01_ema_fbn", "uq_both_fixed1_lr0.0002_wd0.01_ema_fbn",
                "uq_learned_lr0.0002_wd0.01_ema_fbn_s1", "uq_homo_lr0.0002_wd0.01_ema_fbn"):
        f = fuse_level(pd.read_parquet(MET / f"{src}_preds.parquet"), src, "auto")
        j = f.set_index("DHSID_EA").reindex(pairs5.DHSID_EA1.values)
        out[src] = gains(j.y_fused.values, j.y_true.values)
    lab = pd.read_csv(config.LABELS_CSV)
    fh = build_fh(attach_n(lab[lab[config.TARGET].notna()].copy())).set_index("DHSID_EA")
    j = fh.reindex(pairs5.DHSID_EA1.values)
    out["fay_herriot"] = gains(j.y_fh.values, j[config.TARGET].values)
    learned = attach_true_var_a(pd.read_parquet(
        MET / "uq_learned_lr0.0002_wd0.01_ema_fbn_s1_preds.parquet"))
    te = learned[learned.split == "test"]
    out["corr_learned_var_e_vs_var_a"] = round(float(np.corrcoef(te.var_e, te.var_a_true)[0, 1]), 3)
    return out


# --------------------------------------------------------------------------- #
# 6. time split: how much of the "temporal drop" is India (an unseen country)
# --------------------------------------------------------------------------- #
def timesplit_india() -> dict:
    root = config.PROJECT_ROOT / "outputs_timesplit"
    ix = pd.read_parquet(root / "index.parquet")
    seen = set(ix[ix.split == "train"].cname)
    te = ix[ix.split == "test"]
    out = {"test_n": int(len(te)), "india_share": round(float((te.cname == "IA").mean()), 3),
           "unseen_countries": te[~te.cname.isin(seen)].cname.value_counts().to_dict()}
    for name in ("uq_both_lr0.0002_wd0.01_ema_fbn", "uq_homo_lr0.0002_wd0.01_ema_fbn",
                 "baseline_rf", "baseline_ridge"):
        p = pd.read_parquet(root / "metrics" / f"{name}_preds.parquet")
        p = p[p.split == "test"]
        m = p.cname.isin(seen)
        out[name] = {"all": round(_r2(p.y_true, p.y_pred), 3),
                     "seen_countries": round(_r2(p.y_true[m], p.y_pred[m]), 3),
                     "india": round(_r2(p.y_true[p.cname == "IA"], p.y_pred[p.cname == "IA"]), 3)}
    return out


# --------------------------------------------------------------------------- #
# 7. change task: pairing radius actually used, country mix of the test pairs
# --------------------------------------------------------------------------- #
def change_protocol(pairs5) -> dict:
    nn = pd.read_parquet(config.OUTPUT_DIR / "pairs_delta-nn.parquet")
    keep5 = set(zip(pairs5.DHSID_EA1, pairs5.DHSID_EA2))
    out = {"pairs_delta_nn": int(len(nn)),
           "rural_beyond_5km": int(((nn.urban == "R") & (nn.dist_km > 5)).sum())}
    for name in ("delta_both_nn_time", "delta_difflevels_both"):
        p = pd.read_parquet(MET / f"{name}_preds.parquet")
        t = p[p.split == "test"]
        in5 = np.array([k in keep5 for k in zip(t.DHSID_EA1, t.DHSID_EA2)])
        out[name] = {"test_n": int(len(t)), "r2": round(_r2(t.y_true, t.y_pred), 4),
                     "r2_on_2_5km_pairs": round(_r2(t.y_true[in5], t.y_pred[in5]), 4),
                     "n_2_5km": int(in5.sum()),
                     "test_pairs_by_country_split": t.cname.map(_csplit).value_counts().to_dict()}
    d = pd.read_parquet(MET / "delta_admin_resnet_difflevels_preds.parquet")
    d = d[d.split == "test"]
    out["district_pairs_by_country"] = d.cname.value_counts().to_dict()
    out["district_r2_without_TZ"] = round(_r2(d.y_true[d.cname != "TZ"], d.y_pred[d.cname != "TZ"]), 3)
    return out


# --------------------------------------------------------------------------- #
# 8. difference-of-levels cluster change across the representation ladder,
#    held-out-country pairs, on both pair sets (pins the 0.016-0.029 numbers)
# --------------------------------------------------------------------------- #
LADDER = {"resnet_homo": "uq_homo_lr0.0002_wd0.01_ema_fbn",
          "resnet_sane": "uq_both_2stage",
          "dinov3_rgb": "featsane_both_dino",
          "prithvi_spec": "featsane_both_dino+spec_prithvi",
          "dinov3_spec_concat": "featsane_both_dino+spec",
          "sane_f": "hybridsane_both_flag_2stage",
          "lora_ft_spec": "featsane_both_dino+spec_dinoft"}


def change_ladder(pairs5, rng) -> dict:
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")["groups"]
    nn = pd.read_parquet(config.OUTPUT_DIR / "pairs_delta-nn.parquet")
    out = {}
    for name, p in (("nn_10km", nn), ("repeated_2_5km", pairs5)):
        h = p[p.cname.map(_csplit) != "train"].reset_index(drop=True)
        dy = (h.y2 - h.y1).values
        s2 = h.urban.str[0].map(est)
        lam = 1 - (s2 / h.n1 + s2 / h.n2).mean() / dy.var()
        rows = {}
        for lab, src in LADDER.items():
            f = pd.read_parquet(MET / f"{src}_preds.parquet").set_index("DHSID_EA").y_pred
            dp = f.reindex(h.DHSID_EA2).values - f.reindex(h.DHSID_EA1).values
            boots = [_r2(dy[i], dp[i]) for i in
                     (rng.integers(0, len(h), len(h)) for _ in range(500))]
            rows[lab] = {"r2": round(_r2(dy, dp), 4),
                         "ci95": [round(float(q), 4) for q in np.percentile(boots, [2.5, 97.5])]}
        out[name] = {"n_heldout_pairs": int(len(h)), "lambda_change": round(float(lam), 3),
                     "ladder": rows}
    return out


# --------------------------------------------------------------------------- #
# 9. corrections to submitted numbers (verified against the code)
# --------------------------------------------------------------------------- #
def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def district_code_drift(idx) -> dict:
    """adm1dhs codes are survey-specific: some district pairs compare different
    regions. Drop pairs whose cluster centroid moves > 50/100 km between rounds."""
    cen = idx.groupby(["cname", "adm1dhs", "year"])[["lat", "lon"]].mean()
    out = {}
    for tag in ("resnet", "sanef"):
        t = pd.read_parquet(MET / f"delta_admin_{tag}_difflevels_preds.parquet")
        t = t[t.split == "test"]
        c1 = cen.reindex(pd.MultiIndex.from_arrays([t.cname, t.adm1dhs, t.year1])).values
        c2 = cen.reindex(pd.MultiIndex.from_arrays([t.cname, t.adm1dhs, t.year2])).values
        shift = _haversine(c1[:, 0], c1[:, 1], c2[:, 0], c2[:, 1])
        res = {"n": int(len(t)), "r2": round(_r2(t.y_true, t.y_pred), 3),
               "R2_determination": round(float(1 - ((t.y_true - t.y_pred) ** 2).sum()
                                               / ((t.y_true - t.y_true.mean()) ** 2).sum()), 3)}
        for km in (100, 50):
            m = shift <= km
            res[f"r2_shift_le_{km}km"] = round(_r2(t.y_true[m], t.y_pred[m]), 3)
            res[f"n_dropped_{km}km"] = int((~m).sum())
        out[tag] = res
    return out


def conformal_corrected() -> dict:
    """Split-conformal intervals are mu +/- q*sigma; uq_metrics scored them as
    mu +/- 1.645*q*sigma. Correct test coverage and width."""
    out = {}
    for src in ("uq_homo_lr0.0002_wd0.01_ema_fbn", "uq_both_2stage",
                "featsane_both_dino", "hybridsane_both_flag_2stage"):
        p = pd.read_parquet(MET / f"{src}_preds.parquet")
        v, t = p[p.split == "val"], p[p.split == "test"]
        sv = np.abs(v.y_true - v.y_pred) / np.sqrt(v.var_tot)
        q = float(np.quantile(sv, min(1.0, np.ceil((len(sv) + 1) * 0.9) / len(sv))))
        st = np.abs(t.y_true - t.y_pred) / np.sqrt(t.var_tot)
        out[src] = {"q": round(q, 3), "test_cov": round(float(np.mean(st <= q)), 3),
                    "test_width": round(float(np.mean(2 * q * np.sqrt(t.var_tot))), 2)}
    return out


def fusion_s2_one(pairs5) -> dict:
    """The submitted s^2=1 fusion row kept the ESTIMATED s^2 in the weights."""
    d = attach_true_var_a(pd.read_parquet(
        MET / "uq_both_fixed1_lr0.0002_wd0.01_ema_fbn_preds.parquet"))
    tau2 = np.maximum(d.var_e.values, 1e-3)
    tgt = pairs5.y2.values
    out = {}
    for name, va in (("s2_one_in_weights", 1.0 / d.n_hh.values),
                     ("estimated_s2_in_weights", d.var_a_true.values)):
        lam = tau2 / (tau2 + va)
        fused = pd.Series(lam * d.y_true.values + (1 - lam) * d.y_pred.values,
                          index=d.DHSID_EA).reindex(pairs5.DHSID_EA1.values).values
        raw = d.set_index("DHSID_EA").y_true.reindex(pairs5.DHSID_EA1.values).values
        out[name] = round(100 * (1 - np.mean((fused - tgt) ** 2) / np.mean((raw - tgt) ** 2)), 1)
    return out


def lsms_corrected() -> dict:
    """LSMS `ea` codes are unique only within state x lga, and GHS-Panel
    re-interviews the same households: redo V1/V2 with proper EA keys."""
    from . import lsms_validate as L
    hh = L.build_index().drop(columns=["ea"])
    keys = pd.read_csv(L.LSMS_DIR / L.HOUSING, low_memory=False)[
        ["wave", "hhid", "state", "lga", "ea"]].drop_duplicates(["wave", "hhid"])
    hh = hh.merge(keys, on=["wave", "hhid"], how="left")
    hh["EA"] = hh.state.astype(str) + "_" + hh.lga.astype(str) + "_" + hh.ea.astype(str)
    hh = hh[hh.wave.isin([1, 2])]
    g = hh.groupby(["wave", "EA"]).w_index
    ea = pd.DataFrame({"mean": g.mean(), "n": g.size(), "s2": g.var(ddof=1)}).reset_index()
    ea = ea[ea.n >= 3].dropna()
    pw = ea.pivot_table(index="EA", columns="wave", values=["mean", "n", "s2"]).dropna()
    tot = float((pw[("mean", 2)] - pw[("mean", 1)]).var(ddof=0))
    fresh = float(np.mean(pw[("s2", 1)] / pw[("n", 1)] + pw[("s2", 2)] / pw[("n", 2)]))
    m = hh.pivot_table(index=["EA", "hhid"], columns="wave", values="w_index").dropna()
    dz = (m[2] - m[1]).groupby(level="EA").agg(["mean", "var", "size"])
    dz = dz[dz["size"] >= 3]
    panel = float(np.mean(dz["var"] / dz["size"]) / dz["mean"].var(ddof=0))
    return {"true_s2_within_EA": round(float(np.average(ea.s2, weights=ea.n)), 3),
            "max_households_per_EA": int(ea.n.max()), "panel_EAs": int(len(pw)),
            "sampling_share_fresh_draw_pct": round(100 * fresh / tot, 1),
            "sampling_share_panel_correct_pct": round(100 * panel, 1),
            "household_corr_wave1_wave2": round(float(np.corrcoef(m[1], m[2])[0, 1]), 3)}


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    idx = pd.read_parquet(config.INDEX_PARQUET)
    pairs5 = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    res = {"s2_identification": s2_identification(idx, rng),
           "binary_recovery_under5": binary_recovery(),
           "gap_orderings": gap_orderings(pairs5),
           "aggregation_split": aggregation_split(idx, rng),
           "fusion_by_country_split": fusion_by_split(pairs5),
           "timesplit_india": timesplit_india(),
           "change_protocol": change_protocol(pairs5),
           "change_ladder_heldout": change_ladder(pairs5, rng),
           "district_code_drift": district_code_drift(idx),
           "conformal_corrected": conformal_corrected(),
           "fusion_s2_one": fusion_s2_one(pairs5),
           "lsms_corrected": lsms_corrected()}
    save_json(res, MET / "correction_checks.json")
    log.info("wrote %s", MET / "correction_checks.json")


if __name__ == "__main__":
    main()
