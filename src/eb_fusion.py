"""
Empirical-Bayes posterior fusion (Innovations A + C).

Generative model (whose marginal ML is exactly our n-anchored loss):
    mu_c ~ N(m_theta(x_c), tau^2(x_c))        satellite prior
    y_c | mu_c ~ N(mu_c, s^2/n_c)             survey observation
Posterior (closed form):
    mu_hat = lam*y + (1-lam)*m,   lam = tau^2 / (tau^2 + s^2/n)
    var    = tau^2 * (s^2/n) / (tau^2 + s^2/n)  <= min(tau^2, s^2/n)
so the fused estimate provably dominates BOTH the raw survey label and the
satellite prediction under the model. lam is also the answer to the title
question: 1-lam is the information share the satellite contributes.

Change maps (Innovation C): same algebra on differences,
    rho = tau_D^2 / (tau_D^2 + s^2(1/n1 + 1/n2)),
    Delta_hat = rho*(y2-y1) + (1-rho)*(m2-m1).

Validation (no microdata needed): within each district(x year), split clusters
50/50; estimate the mean of held-out half B from half A using (raw labels |
fused labels | satellite only). Fused should beat raw wherever the satellite
carries signal. Repeated R times; test split only.

Usage:
    python -m src.eb_fusion --task level  --level-preds outputs/metrics/uq_both_preds.parquet
    python -m src.eb_fusion --task change --level-preds outputs/metrics/uq_both_preds.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .change_admin import attach_true_var_a
from .exp_log import append_row
from .utils import get_logger, save_json

log = get_logger()

_EPS = 1e-3


def _tau2(df: pd.DataFrame, src_name: str, mode: str) -> np.ndarray:
    """Prior variance tau^2 from the level model's var_e.

    'both'/'anchored' runs already learn var_e as the LATENT residual (their
    loss adds var_a separately) -> use directly. 'homo'/'learned' var_e
    includes the label noise -> subtract var_a. mode=auto picks by run name.
    """
    ve = df["var_e"].values.astype(float)
    if mode == "direct" or (mode == "auto" and
                            ("both" in src_name or "anchored" in src_name)):
        return np.maximum(ve, _EPS)
    return np.maximum(ve - df["var_a_true"].values, _EPS)


def fuse_level(preds: pd.DataFrame, src_name: str, tau_mode: str) -> pd.DataFrame:
    df = attach_true_var_a(preds)
    tau2 = _tau2(df, src_name, tau_mode)
    va = df["var_a_true"].values
    lam = tau2 / (tau2 + va)
    df["tau2"] = tau2
    df["lam"] = lam
    df["y_fused"] = lam * df["y_true"].values + (1 - lam) * df["y_pred"].values
    df["var_fused"] = tau2 * va / (tau2 + va)
    log.info("fusion: mean lam=%.3f (satellite share %.1f%%) | "
             "mean var: survey=%.3f  satellite=%.3f  fused=%.3f",
             lam.mean(), 100 * (1 - lam.mean()), va.mean(), tau2.mean(),
             df["var_fused"].mean())
    return df


def holdout_validation(df: pd.DataFrame, est_cols: dict[str, str],
                       target_col: str, unit_cols: list[str],
                       min_members: int = 6, reps: int = 20,
                       seed: int = config.SEED) -> dict:
    """Within-unit 50/50 split: estimate mean(target of B) from half A."""
    rng = np.random.default_rng(seed)
    te = df[df["split"] == "test"]
    sq_err = {k: [] for k in est_cols}
    n_units = 0
    for _, g in te.groupby(unit_cols):
        if len(g) < min_members:
            continue
        n_units += 1
        for _ in range(reps):
            perm = rng.permutation(len(g))
            half = len(g) // 2
            A, B = g.iloc[perm[:half]], g.iloc[perm[half:]]
            tgt = B[target_col].mean()
            for k, col in est_cols.items():
                sq_err[k].append((A[col].mean() - tgt) ** 2)
    out = {"n_units": n_units, "reps": reps,
           "mse": {k: float(np.mean(v)) for k, v in sq_err.items()}}
    raw = out["mse"].get("raw", np.nan)
    for k, v in out["mse"].items():
        out[f"gain_vs_raw_{k}"] = float(1 - v / raw) if raw else np.nan
    # per-comparison win rate of fused over raw
    if "fused" in sq_err and "raw" in sq_err:
        out["fused_winrate"] = float(np.mean(
            np.array(sq_err["fused"]) < np.array(sq_err["raw"])))
    return out


def revisit_validation(df: pd.DataFrame) -> dict:
    """PRIMARY validation: predict an independent revisit of the location.

    For repeated-survey pairs, the round-2 label y2 has noise independent of
    everything computed from round 1, so MSE(est(round1), y2) is an unbiased
    comparison. Real change inflates all estimators equally. The EB posterior
    should beat the raw label, with the gain growing with sigma_a^2 (rural).
    """
    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_repeated.parquet")
    j1 = df.set_index("DHSID_EA").reindex(pairs["DHSID_EA1"].values)
    ok = j1["y_true"].notna().values
    p, j1 = pairs[ok], j1[ok]
    tgt = p["y2"].values
    ests = {"raw": j1["y_true"].values, "fused": j1["y_fused"].values,
            "satellite": j1["y_pred"].values}
    out = {"n_pairs": int(len(p)),
           "mse": {k: float(np.mean((v - tgt) ** 2)) for k, v in ests.items()}}
    out["gain_vs_raw_fused"] = 1 - out["mse"]["fused"] / out["mse"]["raw"]
    out["fused_winrate"] = float(np.mean(
        (ests["fused"] - tgt) ** 2 < (ests["raw"] - tgt) ** 2))
    for u in ("R", "U"):
        m = (p["urban"] == u).values
        g = {k: float(np.mean((v[m] - tgt[m]) ** 2)) for k, v in ests.items()}
        out[f"gain_{u}"] = 1 - g["fused"] / g["raw"]
    return out


def run_level(args) -> None:
    src = args.level_preds.split("/")[-1].replace("_preds.parquet", "")
    preds = pd.read_parquet(args.level_preds)
    if "adm1dhs" not in preds.columns:
        idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "adm1dhs"]]
        preds = preds.merge(idx, on="DHSID_EA", how="left")
    df = fuse_level(preds, src, args.tau_mode)
    name = f"fusion_{src}_level"
    df.to_parquet(config.METRICS_DIR / f"{name}.parquet", index=False)

    rev = revisit_validation(df)
    log.info("REVISIT VALIDATION (primary): MSE raw=%.4f fused=%.4f sat=%.4f"
             " | fused gain=%.1f%% (rural %.1f%%, urban %.1f%%) winrate=%.2f",
             rev["mse"]["raw"], rev["mse"]["fused"], rev["mse"]["satellite"],
             100 * rev["gain_vs_raw_fused"], 100 * rev["gain_R"],
             100 * rev["gain_U"], rev["fused_winrate"])

    val = holdout_validation(
        df, {"raw": "y_true", "fused": "y_fused", "satellite": "y_pred"},
        target_col="y_true", unit_cols=["cname", "adm1dhs", "year"],
        min_members=args.min_members, reps=args.reps)
    log.info("district holdout (secondary): MSE raw=%.4f fused=%.4f sat=%.4f "
             "| gain=%.1f%% (district-correlated satellite bias caps this one)",
             val["mse"]["raw"], val["mse"]["fused"], val["mse"]["satellite"],
             100 * val["gain_vs_raw_fused"])
    # lambda profile by survey size (the "information share" curve)
    df["n_bin"] = pd.qcut(df["n_hh"], 4, duplicates="drop").astype(str)
    prof = df.groupby(["n_bin"])["lam"].mean().to_dict()
    report = {"source": src, "mean_lam": float(df["lam"].mean()),
              "satellite_share": float(1 - df["lam"].mean()),
              "lam_by_n_quartile": prof, "revisit": rev,
              "district_holdout": val}
    save_json(report, config.METRICS_DIR / f"{name}_metrics.json")
    append_row(name, "test", "fusion",
               {"rmse": float(np.sqrt(rev["mse"]["fused"]))},
               note=(f"REVISIT MSE raw={rev['mse']['raw']:.4f} "
                     f"fused={rev['mse']['fused']:.4f} "
                     f"gain={100*rev['gain_vs_raw_fused']:.1f}% "
                     f"(R {100*rev['gain_R']:.1f}%/U {100*rev['gain_U']:.1f}%) "
                     f"lam={df['lam'].mean():.2f}; district gain="
                     f"{100*val['gain_vs_raw_fused']:.1f}%"))
    _plot_level(df, rev, name)


def run_change(args) -> None:
    src = args.level_preds.split("/")[-1].replace("_preds.parquet", "")
    lvl = pd.read_parquet(args.level_preds)
    lvl = attach_true_var_a(lvl)
    lvl["tau2"] = _tau2(lvl, src, args.tau_mode)
    cols = lvl.set_index("DHSID_EA")

    pairs = pd.read_parquet(config.OUTPUT_DIR / "pairs_delta-nn.parquet")
    for side in ("1", "2"):
        j = cols.reindex(pairs[f"DHSID_EA{side}"].values)
        pairs[f"m{side}"] = j["y_pred"].values
        pairs[f"tau2_{side}"] = j["tau2"].values
        pairs[f"va_{side}"] = j["var_a_true"].values
        pairs[f"split_{side}"] = j["split"].values
    pairs = pairs.dropna(subset=["m1", "m2"]).copy()
    pairs["split"] = pairs["split_time"]

    sigD = pairs["va_1"].values + pairs["va_2"].values
    tauD = pairs["tau2_1"].values + pairs["tau2_2"].values
    rho = tauD / (tauD + sigD)
    pairs["dy"] = pairs["y2"] - pairs["y1"]
    pairs["dm"] = pairs["m2"] - pairs["m1"]
    pairs["rho"] = rho
    pairs["d_fused"] = rho * pairs["dy"] + (1 - rho) * pairs["dm"]
    pairs["var_fused"] = tauD * sigD / (tauD + sigD)
    log.info("CHANGE fusion (cluster scale): mean rho=%.3f -> satellite share "
             "of the posterior = %.1f%%", rho.mean(), 100 * (1 - rho.mean()))

    name = f"fusion_{src}_change"
    pairs.to_parquet(config.METRICS_DIR / f"{name}.parquet", index=False)

    # validation: within-district pair-split (needs adm1 of member 1)
    idx = pd.read_parquet(config.INDEX_PARQUET)[["DHSID_EA", "adm1dhs"]]
    pairs = pairs.merge(idx, left_on="DHSID_EA1", right_on="DHSID_EA",
                        how="left")
    val = holdout_validation(
        pairs, {"raw": "dy", "fused": "d_fused", "satellite": "dm"},
        target_col="dy", unit_cols=["cname", "adm1dhs"],
        min_members=max(args.min_members, 4), reps=args.reps)
    log.info("HOLDOUT (district change, test): MSE raw=%.4f fused=%.4f "
             "sat=%.4f | fused gain=%.1f%%  winrate=%.2f",
             val["mse"]["raw"], val["mse"]["fused"], val["mse"]["satellite"],
             100 * val["gain_vs_raw_fused"], val.get("fused_winrate", np.nan))

    report = {"source": src, "mean_rho_cluster": float(rho.mean()),
              "satellite_share_cluster": float(1 - rho.mean()),
              "holdout": val}
    # district-scale rho, if the admin change task has been run
    admin_p = config.METRICS_DIR / "delta_admin_difflevels_preds.parquet"
    if admin_p.exists():
        ad = pd.read_parquet(admin_p)
        tau_d = np.maximum(ad["var_e"].values - ad["var_a"].mean(), _EPS)
        rho_d = tau_d / (tau_d + ad["var_a"].values)
        report["mean_rho_district"] = float(rho_d.mean())
        report["satellite_share_district"] = float(1 - rho_d.mean())
        log.info("district-scale mean rho=%.3f (satellite share %.1f%%)",
                 rho_d.mean(), 100 * (1 - rho_d.mean()))
    save_json(report, config.METRICS_DIR / f"{name}_metrics.json")
    append_row(name, "test", "fusion",
               {"rmse": float(np.sqrt(val["mse"]["fused"]))},
               note=(f"holdout dMSE raw={val['mse']['raw']:.4f} "
                     f"fused={val['mse']['fused']:.4f} "
                     f"gain={100*val['gain_vs_raw_fused']:.1f}% "
                     f"rho={rho.mean():.2f}"))
    _plot_change(pairs, name)


def _plot_level(df, rev, name) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].hist(df["lam"], bins=40, color="tab:blue")
    axes[0].set(xlabel="lambda (weight on survey label)",
                title=f"Posterior weights (mean={df['lam'].mean():.2f})")
    ks = ["raw", "fused", "satellite"]
    axes[1].bar(ks, [rev["mse"][k] for k in ks],
                color=["gray", "tab:green", "tab:blue"])
    axes[1].set(ylabel="MSE vs independent revisit label",
                title=f"Revisit validation: fused beats raw survey by "
                      f"{100*rev['gain_vs_raw_fused']:.1f}%")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / f"{name}.png", dpi=140)
    plt.close(fig)


def _plot_change(pairs, name) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.hist(pairs["rho"], bins=40, color="tab:purple")
    ax.set(xlabel="rho (weight on observed survey change)",
           title=f"How much change can satellites see?\n"
                 f"satellite posterior share = {100*(1-pairs['rho'].mean()):.0f}%"
                 f" at cluster scale")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / f"{name}.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Empirical-Bayes posterior fusion")
    ap.add_argument("--task", required=True, choices=["level", "change"])
    ap.add_argument("--level-preds",
                    default=str(config.METRICS_DIR / "uq_both_preds.parquet"))
    ap.add_argument("--tau-mode", default="auto",
                    choices=["auto", "direct", "subtract"])
    ap.add_argument("--min-members", type=int, default=6)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    (run_level if args.task == "level" else run_change)(args)


if __name__ == "__main__":
    main()
