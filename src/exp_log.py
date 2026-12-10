"""
Cumulative experiment log -- one append-only CSV so every run we ever do is
recorded side by side: outputs/experiment_log.csv

Columns: timestamp, name, task (level/change/fusion), split, kind (acc/uq),
r2, R2, rmse, mae, nll, ece, cov90, width, ause, note.

It is appended automatically by evaluate.evaluate_predictions (kind=acc) and
uq_metrics.evaluate_uq_predictions (kind=uq); analysis modules append their own
rows (kind=fusion etc.). Nothing is ever overwritten.

Backfill every result currently on disk (run once):
    python -m src.exp_log --backfill
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from . import config
from .utils import get_logger

log = get_logger()

LOG_CSV = config.OUTPUT_DIR / "experiment_log.csv"
FIELDS = ["timestamp", "name", "task", "split", "kind", "r2", "R2", "rmse",
          "mae", "nll", "ece", "cov90", "width", "ause", "note"]


def _task_of(name: str) -> str:
    if name.startswith(("delta_", "change_")):
        return "change"
    if name.startswith(("fusion_", "eb_")):
        return "fusion"
    return "level"


def append_row(name: str, split: str, kind: str, metrics: dict,
               note: str = "", ts: str | None = None) -> None:
    """Append one metrics row. Unknown metric keys are ignored silently."""
    cov = f"coverage{int(config.COVERAGE_LEVEL * 100)}"
    row = {
        "timestamp": ts or datetime.now().strftime("%Y-%m-%d %H:%M"),
        "name": name, "task": _task_of(name), "split": split, "kind": kind,
        "r2": metrics.get("r2_pearson"), "R2": metrics.get("R2_determination"),
        "rmse": metrics.get("rmse"), "mae": metrics.get("mae"),
        "nll": metrics.get("nll"), "ece": metrics.get("ece"),
        "cov90": metrics.get(cov), "width": metrics.get("interval_width"),
        "ause": metrics.get("ause"), "note": note,
    }
    new_file = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in row.items()})


def backfill() -> None:
    """Import every *_metrics.json already on disk (once)."""
    n = 0
    for p in sorted(config.METRICS_DIR.glob("*_metrics.json")):
        with open(p) as f:
            rep = json.load(f)
        kind = "uq" if p.name.endswith("_uq_metrics.json") else "acc"
        ts = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        for split, m in rep.get("splits", {}).items():
            if split == "train":
                continue
            append_row(rep["model"], split, kind, m, note="backfill", ts=ts)
            n += 1
    log.info("backfilled %d rows -> %s", n, LOG_CSV)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    args = ap.parse_args()
    if args.backfill:
        backfill()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
