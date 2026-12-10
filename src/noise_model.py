"""
Survey-design noise model -- the core of SG-UQ-Change.

A DHS cluster label is the mean over a finite sample of n households:
    y_c = (1/n_c) * sum_h z_ch,   Var(y_c | mu_c) = s_c^2 / n_c =: sigma_a^2(c)
where mu_c is the (unobservable) true cluster mean and s_c^2 the within-cluster
household variance of the index. sigma_a^2 is *aleatoric label noise fixed by
survey design* -- no model can remove it, and it caps the attainable r^2.

For a change label  dy = y_c(t2) - y_c(t1)  the two survey noises compound:
    sigma_a^2(dy) = s_1^2/n_1 + s_2^2/n_2
which is why temporal r^2 lags spatial r^2 even for a perfect model.

s^2 estimation routes (config.S2_ROUTE):
  "prior"   -- s^2 estimated from repeated-survey disagreement (regress the
               squared disagreement of near-identical locations on 1/n_1+1/n_2;
               the slope IS s^2), with urban/rural x country shrinkage. Falls
               back to config.S2_PRIOR if no pairs are given.
  "learned" -- same parameterisation, but the group multipliers are free
               parameters fitted on val NLL (see train_uq.py --fit-s2).
  "dhs"     -- exact within-cluster HV271 variance from DHS microdata
               (drop-in: put a csv with columns DHSID_EA,s2 at RAW_DIR/dhs_s2.csv).

Key quantities:
  reliability lambda = (Var(y) - E[sigma_a^2]) / Var(y)      (in [0,1])
  ceiling on Pearson r^2 against noisy labels:  r^2 <= lambda
  attenuation-corrected r^2:  r^2_corr = r^2_obs / lambda
  gap decomposition (level vs change, exact identity):
      r2_lvl - r2_dy = r2c_lvl*(lam_lvl - lam_dy)          [irreducible: noise]
                     + (r2c_lvl - r2c_dy)*lam_dy           [model-addressable]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .utils import get_logger

log = get_logger()


# --------------------------------------------------------------------------- #
# n_* handling
# --------------------------------------------------------------------------- #
def n_column(target: str = config.TARGET) -> str:
    return config.N_HH_COLUMN[target]


def attach_n(df: pd.DataFrame, target: str = config.TARGET) -> pd.DataFrame:
    """Add a clean `n_hh` column (household count behind the target label)."""
    df = df.copy()
    n = pd.to_numeric(df[n_column(target)], errors="coerce")
    med = float(n.median())
    df["n_hh"] = n.fillna(med).clip(lower=1.0)
    return df


# --------------------------------------------------------------------------- #
# s^2 estimation
# --------------------------------------------------------------------------- #
def fit_s2_within_strata(df: pd.DataFrame, target: str = config.TARGET,
                         min_stratum: int = 8,
                         k: float = config.S2_SHRINKAGE_K,
                         quiet: bool = False) -> dict:
    """PRIMARY labels-only s^2 estimator: within-stratum variance components.

    Within a homogeneous stratum (country x urban x survey-year x admin1) all
    clusters share one survey round, so there is NO real temporal change. Their
    observed-mean dispersion decomposes as
        E[(y_c - ybar_stratum)^2] ~= sigma_b^2 + s^2 / n_c
    where sigma_b^2 is genuine between-cluster variation (a stratum intercept)
    and s^2/n_c is the survey-design sampling noise we want. Sweeping out the
    stratum means (a fixed-effects / within transform) removes sigma_b^2 and the
    slope of the demeaned (y-ybar)^2 on the demeaned 1/n_c IS s^2. This is
    cross-sectional, so it is not confounded by real change (unlike the
    repeated-survey pair regression, which it supersedes as an estimator).

    Returns s2 global, per-(country|urban) shrunk multipliers, and fit stats.
    """
    df = attach_n(df, target).copy()
    df = df[df[target].notna()]
    df["U"] = df["urban"].astype(str).str.upper().str[0]
    adm = df["adm1dhs"].astype(str) if "adm1dhs" in df else "0"
    df["stratum"] = (df["cname"].astype(str) + "|" + df["U"] + "|"
                     + df["year"].astype(str) + "|" + adm)
    df["K"] = df.groupby("stratum")[target].transform("size")
    df = df[df["K"] >= min_stratum].copy()
    if len(df) == 0:
        return {"s2": config.S2_PRIOR, "t": np.nan, "n_clusters": 0,
                "n_strata": 0, "sigma_b2": np.nan}

    df["ybar"] = df.groupby("stratum")[target].transform("mean")
    df["x"] = 1.0 / df["n_hh"]
    df["d2"] = (df[target] - df["ybar"]) ** 2
    df["xw"] = df["x"] - df.groupby("stratum")["x"].transform("mean")
    df["d2w"] = df["d2"] - df.groupby("stratum")["d2"].transform("mean")

    sxx = float((df["xw"] ** 2).sum())
    slope = float((df["xw"] * df["d2w"]).sum() / sxx) if sxx > 0 else np.nan
    resid = df["d2w"] - slope * df["xw"]
    dof = max(len(df) - df["stratum"].nunique(), 1)
    se = float(np.sqrt((resid ** 2).sum() / sxx / dof)) if sxx > 0 else np.nan
    s2_glob = float(np.clip(slope, 1e-3, None))
    sigma_b2 = float((df["d2"] - slope * df["x"]).mean())

    # Group slopes by urban status only (U / R) -- the dominant heterogeneity
    # axis, with tens of thousands of clusters per group so the within-estimator
    # is stable (country x urban was far too noisy). Lightly shrunk to global.
    groups: dict[str, float] = {}
    for key, g in df.groupby("U"):
        gsxx = float((g["xw"] ** 2).sum())
        if len(g) < 200 or gsxx <= 0:
            continue
        raw = float((g["xw"] * g["d2w"]).sum() / gsxx)
        raw = float(np.clip(raw, 0.25 * s2_glob, 4.0 * s2_glob))
        m = len(g)
        groups[str(key)] = (m * raw + k * s2_glob) / (m + k)

    if not quiet:
        log.info("within-strata s2=%.3f (t=%.1f, %d clusters, %d strata); "
                 "sigma_b2=%.3f; groups=%s",
                 s2_glob, slope / se if se else np.nan,
                 len(df), df["stratum"].nunique(), sigma_b2,
                 {kk: round(vv, 2) for kk, vv in groups.items()})
    return {"s2": s2_glob, "slope_raw": slope, "se": se,
            "t": slope / se if se else np.nan, "sigma_b2": sigma_b2,
            "n_clusters": int(len(df)), "n_strata": int(df["stratum"].nunique()),
            "groups": groups}


def fit_s2_from_pairs(pairs: pd.DataFrame) -> dict:
    """Repeated-survey disagreement regression -- now a VALIDATION, not the
    estimator (see fit_s2_within_strata). Because DHS does not resurvey the
    same households, pair disagreement is dominated by real between-location
    and temporal variation, so this slope is a confounded s^2 estimate; we keep
    it to overlay the noise-model prediction against observed disagreement.

    E[(y1 - y2)^2] = s^2*(1/n1 + 1/n2) + Var(true change) + jitter term.
    Returns {"s2": slope, "intercept": ., "se": ., "t": ., "n_pairs": .}
    """
    d2 = (pairs["y1"].values - pairs["y2"].values) ** 2
    x = 1.0 / pairs["n1"].values + 1.0 / pairs["n2"].values
    X = np.column_stack([np.ones_like(x), x])
    coef, res, *_ = np.linalg.lstsq(X, d2, rcond=None)
    resid = d2 - X @ coef
    dof = max(len(d2) - 2, 1)
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(cov[1, 1]))
    slope = float(coef[1])
    return {"s2": slope, "intercept": float(coef[0]), "se": se,
            "t": slope / se if se > 0 else np.nan, "n_pairs": int(len(d2))}


def fit_s2_groups(pairs: pd.DataFrame,
                  k: float = config.S2_SHRINKAGE_K) -> tuple[float, dict]:
    """Global s^2 + per-(urban, country) multipliers with shrinkage.

    Each group's raw s^2 comes from the pair regression restricted to that
    group; it is shrunk toward the global estimate with pseudo-count k:
        s2_g = (m_g * s2_g_raw + k * s2_glob) / (m_g + k)
    Groups keyed as f"{cname}|{urban}"; missing groups fall back to global.
    """
    glob = fit_s2_from_pairs(pairs)
    s2_glob = max(glob["s2"], 1e-3)
    groups: dict[str, float] = {}
    for key, g in pairs.groupby(["cname", "urban"]):
        if len(g) < 8:
            continue
        raw = fit_s2_from_pairs(g)["s2"]
        raw = float(np.clip(raw, 1e-3, 10.0 * s2_glob))
        m = len(g)
        groups[f"{key[0]}|{key[1]}"] = (m * raw + k * s2_glob) / (m + k)
    log.info("s2 global=%.4f (t=%.1f, %d pairs); %d shrunk groups",
             s2_glob, glob["t"], glob["n_pairs"], len(groups))
    return s2_glob, groups


def s2_for(df: pd.DataFrame, s2_glob: float | None = None,
           groups: dict | None = None) -> np.ndarray:
    """Per-row s^2 keyed by urban status ('U'/'R'); global s^2 as fallback."""
    if s2_glob is None:
        s2_glob = config.S2_PRIOR
    if not groups:
        return np.full(len(df), s2_glob)
    keys = df["urban"].astype(str).str.upper().str[0]
    return keys.map(lambda kk: groups.get(kk, s2_glob)).values.astype(float)


def load_s2_dhs(df: pd.DataFrame) -> np.ndarray:
    """Route 'dhs': exact per-cluster s^2 from microdata (RAW_DIR/dhs_s2.csv)."""
    path = config.RAW_DIR / "dhs_s2.csv"
    s2 = pd.read_csv(path).set_index("DHSID_EA")["s2"]
    out = df["DHSID_EA"].map(s2)
    if out.isna().any():
        log.warning("dhs s2 missing for %d clusters; median-filled",
                    int(out.isna().sum()))
    return out.fillna(out.median()).values.astype(float)


def sigma_a2(df: pd.DataFrame, s2: np.ndarray | float) -> np.ndarray:
    """Aleatoric label variance sigma_a^2 = DEFF * s^2 / n_hh.

    DEFF (config, default 1) is a design-effect sensitivity multiplier; the
    within-stratum s^2 estimate already absorbs the average design effect."""
    return (config.DEFF * np.asarray(s2, dtype=float)
            / df["n_hh"].values.astype(float))


def delta_sigma_a2(n1, n2, s2_1, s2_2) -> np.ndarray:
    """Aleatoric variance of a change label: DEFF * (s1^2/n1 + s2^2/n2)."""
    return config.DEFF * (np.asarray(s2_1, float) / np.asarray(n1, float)
                          + np.asarray(s2_2, float) / np.asarray(n2, float))


# --------------------------------------------------------------------------- #
# Reliability, ceiling, attenuation correction, gap decomposition
# --------------------------------------------------------------------------- #
def reliability(y: np.ndarray, var_a: np.ndarray) -> float:
    """lambda = signal variance / observed variance, clipped to [0, 1]."""
    vy = float(np.var(np.asarray(y, float)))
    lam = (vy - float(np.mean(var_a))) / max(vy, 1e-12)
    return float(np.clip(lam, 0.0, 1.0))


def ceiling_r2(y: np.ndarray, var_a: np.ndarray) -> float:
    """Upper bound on Pearson r^2 of ANY predictor against these noisy labels."""
    return reliability(y, var_a)


def corrected_r2(r2_obs: float, lam: float) -> float:
    """Attenuation-corrected r^2 = r^2 against the latent true labels."""
    return float(r2_obs / max(lam, 1e-12))


def gap_decomposition(r2_lvl: float, lam_lvl: float,
                      r2_dy: float, lam_dy: float) -> dict:
    """Split (r2_lvl - r2_dy) into noise-irreducible and model-addressable.

    Exact identity: with r2c = r2/lam,
      gap = r2c_lvl*(lam_lvl - lam_dy) + (r2c_lvl - r2c_dy)*lam_dy
    """
    r2c_lvl = corrected_r2(r2_lvl, lam_lvl)
    r2c_dy = corrected_r2(r2_dy, lam_dy)
    gap = r2_lvl - r2_dy
    noise_part = r2c_lvl * (lam_lvl - lam_dy)
    model_part = (r2c_lvl - r2c_dy) * lam_dy
    return {
        "r2_level": r2_lvl, "r2_change": r2_dy, "gap": gap,
        "lambda_level": lam_lvl, "lambda_change": lam_dy,
        "r2_corrected_level": r2c_lvl, "r2_corrected_change": r2c_dy,
        "gap_noise_irreducible": noise_part,
        "gap_model_addressable": model_part,
        "noise_share_of_gap": noise_part / gap if abs(gap) > 1e-9 else np.nan,
    }
