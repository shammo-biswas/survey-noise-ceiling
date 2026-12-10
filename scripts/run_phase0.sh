#!/usr/bin/env bash
# Phase 0 -- full benchmark foundation.
# Prereq: archives extracted (done), Python env with requirements.txt installed.
# Wall clock: features ~1h CPU, ResNet-18 several hours GPU, MOSAIKS ~1-2h.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${SB_PYTHON:-python}
LOGDIR=outputs/logs; mkdir -p "$LOGDIR"

echo "== 0.1 build index =="
$PY -m src.build_index                          2>&1 | tee "$LOGDIR/p0_index.log"

echo "== 0.2 handcrafted features (75-dim) =="
$PY -m src.features --workers 10                2>&1 | tee "$LOGDIR/p0_features.log"

echo "== 0.3 classical baselines (1,2,3) =="
$PY -m src.train_baseline                       2>&1 | tee "$LOGDIR/p0_baselines.log"

echo "== 0.4 MOSAIKS (baseline 4) =="
$PY -m src.mosaiks                              2>&1 | tee "$LOGDIR/p0_mosaiks.log"

echo "== 0.5 ResNet-18 benchmark of record (baseline 5) =="
$PY -m src.train_cnn --epochs 20                2>&1 | tee "$LOGDIR/p0_cnn.log"

echo "Phase 0 done. Check outputs/metrics/baseline_summary.csv"
