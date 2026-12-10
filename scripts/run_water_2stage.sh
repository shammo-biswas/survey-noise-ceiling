#!/usr/bin/env bash
# Water-index row (Supp. G): retrain the water model with the water
# label's own within-stratum s^2 (outputs_water/s2_estimates.json, s2 = 0.88)
# instead of the asset fallback 2.3, using the flagship two-stage recipe:
#   stage 1  anchored mean (lr 2e-4, wd 0.01, EMA, frozen BN, 1 warm-up epoch)
#   stage 2  both, variance head only (--init-from stage 1 --freeze-mean, 5 epochs)
# Run in the foreground so progress is visible:
#   bash scripts/run_water_2stage.sh 2>&1 | tee outputs/logs/cr_water_2stage.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${SB_PYTHON:-python}
export SB_OUTPUT_DIR=${SB_OUTPUT_DIR:-$PWD/outputs_water}
export SB_TARGET=water_index
EXTRA=${EXTRA:-}          # e.g. EXTRA="--max-train 512 --epochs 1" for a smoke test

test -f "$SB_OUTPUT_DIR/s2_estimates.json" || {
  echo "missing $SB_OUTPUT_DIR/s2_estimates.json: run"
  echo "  SB_OUTPUT_DIR=$SB_OUTPUT_DIR SB_TARGET=water_index $PY -m src.estimate_s2"
  exit 1; }

echo "== stage 1: anchored (water s^2 from $SB_OUTPUT_DIR/s2_estimates.json) =="
$PY -m src.train_uq --variant anchored --target water_index \
    --lr 2e-4 --wd 0.01 --ema 0.998 --freeze-bn --warmup-frozen 1 $EXTRA

S1="$SB_OUTPUT_DIR/models/uq_anchored_water_index_lr0.0002_wd0.01_ema_fbn_water_index.pt"
echo "== stage 2: both, variance head only (init from $S1) =="
$PY -m src.train_uq --variant both --target water_index \
    --init-from "$S1" --freeze-mean --epochs ${S2_EPOCHS:-5} $EXTRA

echo "== done: $SB_OUTPUT_DIR/metrics/uq_both_water_index_2stage_* =="
