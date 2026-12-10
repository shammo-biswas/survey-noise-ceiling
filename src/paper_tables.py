"""
Aggregate every run's metrics into the paper tables.

Scans outputs/metrics/ for *_metrics.json (accuracy) and *_uq_metrics.json
(probabilistic) and writes:
    table1_level.csv       level task: r2 / RMSE / NLL / ECE / cov90 / AUSE (test)
    table2_subgroups.csv   poorest-20% & rural test calibration per model
    table3_delta.csv       change task models
    table4_gap.csv         gap decomposition (if src.ceiling has run)
plus markdown copies printed to stdout.

Usage:
    python -m src.paper_tables
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config
from .utils import get_logger

log = get_logger()

COV = f"coverage{int(config.COVERAGE_LEVEL * 100)}"


def _md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table, falling back to plain text if `tabulate` is absent."""
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return df.to_string(index=index)


def _load_json(p: Path) -> dict:
    with open(p) as f:
        return json.load(f)


def collect() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for p in sorted(config.METRICS_DIR.glob("*_metrics.json")):
        if p.name.endswith("_uq_metrics.json"):
            continue
        rep = _load_json(p)
        for split in ("val", "test"):
            if split not in rep.get("splits", {}):
                continue
            m = rep["splits"][split]
            rows.append({"model": rep["model"], "split": split,
                         "r2": m["r2_pearson"], "R2": m["R2_determination"],
                         "rmse": m["rmse"], "mae": m["mae"], "n": m["n"]})
    acc = pd.DataFrame(rows)

    rows = []
    for p in sorted(config.METRICS_DIR.glob("*_uq_metrics.json")):
        rep = _load_json(p)
        for split, m in rep.get("splits", {}).items():
            if split == "train":
                continue
            rows.append({"model": rep["model"], "split": split,
                         "r2": m.get("r2_pearson"), "nll": m.get("nll"),
                         "ece": m.get("ece"), COV: m.get(COV),
                         "width": m.get("interval_width"),
                         "ause": m.get("ause"),
                         # split-conformal recalibrated interval (factor on val)
                         "conf_cov": m.get("conformal_cov"),
                         "conf_width": m.get("conformal_width")})
    uq = pd.DataFrame(rows)
    return acc, uq


def build_tables() -> None:
    acc, uq = collect()
    if len(acc) == 0:
        log.warning("no metrics found yet")
        return

    is_delta = acc["model"].str.startswith("delta_")
    lvl = acc[~is_delta & (acc["split"] == "test")].set_index("model")
    if len(uq):
        uq_d = uq["model"].str.startswith("delta_")
        uq_lvl = uq[~uq_d & (uq["split"] == "test")].set_index("model")
        cols = ["nll", "ece", COV, "width", "ause", "conf_cov", "conf_width"]
        lvl = lvl.join(uq_lvl[[c for c in cols if c in uq_lvl]], how="left")
    lvl = lvl.sort_values("r2", ascending=False).round(4)
    lvl.to_csv(config.METRICS_DIR / "table1_level.csv")
    log.info("TABLE 1 -- level task (test); conf_cov/width = split-conformal "
             "recalibrated (nominal %.2f)\n%s", config.COVERAGE_LEVEL, _md(lvl))

    # subgroup calibration
    rows = []
    for p in sorted(config.METRICS_DIR.glob("*_test_uq_subgroups.csv")):
        df = pd.read_csv(p)
        model = p.name.replace("_test_uq_subgroups.csv", "")
        for sg in ("poorest20", "rural"):
            r = df[df["subgroup"] == sg]
            if len(r):
                r = r.iloc[0]
                rows.append({"model": model, "subgroup": sg,
                             "r2": r["r2_pearson"], "nll": r["nll"],
                             "ece": r["ece"], COV: r[COV]})
    if rows:
        sub = pd.DataFrame(rows).round(4)
        sub.to_csv(config.METRICS_DIR / "table2_subgroups.csv", index=False)
        log.info("TABLE 2 -- subgroup calibration (test)\n%s",
                 _md(sub, index=False))

    dl = acc[is_delta & (acc["split"] == "test")].set_index("model")
    if len(dl):
        if len(uq):
            uq_dl = uq[uq["model"].str.startswith("delta_")
                       & (uq["split"] == "test")].set_index("model")
            dl = dl.join(uq_dl[["nll", "ece", COV, "width", "ause"]], how="left")
        dl = dl.sort_values("r2", ascending=False).round(4)
        dl.to_csv(config.METRICS_DIR / "table3_delta.csv")
        log.info("TABLE 3 -- change task (test)\n%s", _md(dl))

    gap_p = config.METRICS_DIR / "gap_decomposition.json"
    if gap_p.exists():
        dec = _load_json(gap_p)["decomposition"]
        gap = pd.DataFrame([dec]).round(4)
        gap.to_csv(config.METRICS_DIR / "table4_gap.csv", index=False)
        log.info("TABLE 4 -- gap decomposition\n%s", _md(gap, index=False))


if __name__ == "__main__":
    build_tables()
