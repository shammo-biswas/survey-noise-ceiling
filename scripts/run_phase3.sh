#!/usr/bin/env bash
# Phase 3 -- policy simulation + remaining ablations + final tables.
# Prereq: phases 1-2. FM baseline needs the SatMAE checkpoint + timm:
#   pip install timm
#   wget https://zenodo.org/record/7369797/files/fmow_pretrain.pth -O ${SB_RAW_DIR:-data}/fmow_pretrain.pth
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${SB_PYTHON:-python}
LOGDIR=outputs/logs; mkdir -p "$LOGDIR"
EPOCHS=${EPOCHS:-20}

echo "== 3.1 aid-allocation simulation =="
$PY -m src.aid_allocation \
    --preds outputs/metrics/uq_both_preds.parquet \
    --preds outputs/metrics/uq_homo_preds.parquet \
    --preds outputs/metrics/uq_learned_preds.parquet \
    --names ours,homoscedastic,learned-sigma \
      2>&1 | tee "$LOGDIR/p3_aid.log"

echo "== 3.2 band + backbone ablations =="
$PY -m src.train_uq --variant both --no-nightlights --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p3_nonl.log"
$PY -m src.train_uq --variant both --backbone resnet50 --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p3_r50.log"

echo "== 3.3 FM baseline (baseline 6; skipped if ckpt missing) =="
CKPT=${SB_RAW_DIR:-data}/fmow_pretrain.pth
if [ -f "$CKPT" ]; then
  $PY -m src.fm_baseline --ckpt "$CKPT" --variant learned --epochs 8 \
        2>&1 | tee "$LOGDIR/p3_fm_learned.log"
  $PY -m src.fm_baseline --ckpt "$CKPT" --variant both --epochs 8 \
        2>&1 | tee "$LOGDIR/p3_fm_both.log"
else
  echo "SatMAE ckpt not found at $CKPT -- skipping FM baseline"
fi

# 3.4 (optional) multi-task sanity check on a secondary target, e.g.:
#   SB_TARGET=water_index bash -c '$PY -m src.build_index && $PY -m src.train_uq --variant both'
#   (then rebuild the asset_index index: $PY -m src.build_index)

echo "== 3.5 final paper tables =="
$PY -m src.paper_tables         2>&1 | tee "$LOGDIR/p3_tables.log"
echo "Phase 3 done."
