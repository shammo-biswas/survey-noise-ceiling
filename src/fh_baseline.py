"""
Fay-Herriot-style empirical-Bayes shrinkage WITHOUT imagery -- the standard
small-area-estimation baseline: how much of the fusion
gain is generic survey-noise-aware shrinkage, and how much is the satellite?

Estimator (no images anywhere): shrink each cluster label toward its stratum
mean (country x urban x year x admin1, the same strata as the s^2 estimator),
with the classical precision weights,
    mu_hat_c = w_c * y_c + (1 - w_c) * m_S(c),   w_c = tau_b^2 / (tau_b^2 + s^2/n_c),
where m_S is the LEAVE-ONE-OUT stratum mean (no self-information) and tau_b^2
is the between-cluster variance within strata (method-of-moments per stratum,
shrunk toward the global within-stratum estimate sigma_b^2 = 0.64).

Evaluated on the identical revisit protocol as the satellite fusion (Sec. 4.5):
MSE of the round-1 estimator against the independent round-2 label, over the
same 13,378 pairs. Writes metrics/fh_baseline.json.

    python -m src.fh_baseline
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .noise_model import attach_n, s2_for
from .utils import get_logger, load_json, save_json

log = get_logger()


def build_fh(df: pd.DataFrame) -> pd.DataFrame:
    est = load_json(config.OUTPUT_DIR / "s2_estimates.json")
    s2 = s2_for(df, est["s2_global"], est.get("groups", {}))
    df = df.copy()
    df["var_a"] = config.DEFF * s2 / df["n_hh"]
    adm = df["adm1dhs"].astype(str) if "adm1dhs" in df else "0"
    df["stratum"] = (df["cname"].astype(str) + "|"
                     + df["urban"].astype(str).str.upper().str[0] + "|"
                     + df["year"].astype(str) + "|" + adm)

    g = df.groupby("stratum")[config.TARGET]
    cnt = g.transform("size")
    ssum = g.transform("sum")
    df["m_loo"] = (ssum - df[config.TARGET]) / (cnt - 1).clip(lower=1)
    df.loc[cnt < 2, "m_loo"] = np.nan     # singleton strata: no prior mean

    # per-stratum tau_b^2 by method of moments, shrunk to the global sigma_b^2
    sig_b2_global = float(est.get("fit", {}).get("sigma_b2", 0.64))
    disp = df.groupby("stratum").apply(
        lambda s: max(s[config.TARGET].var(ddof=1) - s["var_a"].mean(), 1e-3)
        if len(s) >= 4 else np.nan, include_groups=False)
    kappa = 10.0
    m = df.groupby("stratum").size()
    tau2 = (m * disp.fillna(sig_b2_global) + kappa * sig_b2_global) / (m + kappa)
    df["tau_b2"] = df["stratum"].map(tau2)

    w = df["tau_b2"] / (df["tau_b2"] + df["var_a"])
    df["y_fh"] = w * df[config.TARGET] + (1 - w) * df["m_loo"]
    df.loc[df["m_loo"].isna(), "y_fh"] = df[config.TARGET]   # no prior -> raw
    df["w_fh"] = w
    return df


def main() -> None:
    labels = pd.read_csv(config.LABELS_CSV)
    labels = labels[labels[config.TARGET].notna()].copy()
    labels = attach_n(labels, config.TARGET)
    fh = build_fh(labels).set_index("DHSID_EA")

    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    j1 = fh.reindex(pairs["DHSID_EA1"].values)
    ok = j1[config.TARGET].notna().values
    p, j1 = pairs[ok], j1[ok]
    tgt = p["y2"].values
    ests = {"raw": j1[config.TARGET].values, "fh": j1["y_fh"].values}
    mse = {k: float(np.mean((v - tgt) ** 2)) for k, v in ests.items()}
    out = {"n_pairs": int(len(p)), "mse": mse,
           "gain_vs_raw_pct": round(100 * (1 - mse["fh"] / mse["raw"]), 2),
           "mean_weight_on_label": float(np.nanmean(j1["w_fh"])),
           "note": "no-image Fay-Herriot shrinkage toward LOO stratum mean; "
                   "same revisit protocol/pairs as the satellite fusion"}
    for u in ("R", "U"):
        m_ = (p["urban"] == u).values
        g = {k: float(np.mean((v[m_] - tgt[m_]) ** 2)) for k, v in ests.items()}
        out[f"gain_{u}_pct"] = round(100 * (1 - g["fh"] / g["raw"]), 2)
    save_json(out, config.METRICS_DIR / "fh_baseline.json")
    log.info("FAY-HERRIOT (no images): revisit MSE raw=%.4f fh=%.4f  "
             "gain=%.1f%% (rural %.1f%%, urban %.1f%%)  mean w=%.2f",
             mse["raw"], mse["fh"], out["gain_vs_raw_pct"],
             out["gain_R_pct"], out["gain_U_pct"], out["mean_weight_on_label"])
    log.info("satellite fusion on the SAME pairs: +9.9%% (ResNet) / +12.2%% "
             "(SANE-F) -- the margin over FH is the value of the imagery")


if __name__ == "__main__":
    main()
