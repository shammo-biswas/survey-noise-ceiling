#!/usr/bin/env bash
# Phase 2 -- the change (Delta) task + ceiling / gap decomposition.
# Prereq: phase 1 (s2_estimates.json, uq_both checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${SB_PYTHON:-python}
LOGDIR=outputs/logs; mkdir -p "$LOGDIR"
EPOCHS=${EPOCHS:-20}

echo "== 2.1 build Delta pairs (both jitter-aware routes) =="
$PY -m src.pairing --mode delta-nn              2>&1 | tee "$LOGDIR/p2_pairs_nn.log"
$PY -m src.pairing --mode delta-grid            2>&1 | tee "$LOGDIR/p2_pairs_grid.log"

echo "== 2.2 naive baseline 10: difference of level predictions =="
$PY -m src.train_delta --diff-of-levels outputs/models/uq_both_asset_index.pt \
      2>&1 | tee "$LOGDIR/p2_difflevels.log"

echo "== 2.3 siamese variants (baseline 11 = homo; OURS = anchored/both) =="
for v in homo learned anchored both; do
  $PY -m src.train_delta --variant $v --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p2_delta_$v.log"
done

echo "== 2.4 pairing-design ablation (grid route) + country-split ablation =="
$PY -m src.train_delta --variant both --route grid --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p2_delta_grid.log"
$PY -m src.train_delta --variant both --split-by country --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p2_delta_country.log"

echo "== 2.5 DISTRICT (admin1) change task -- the corrected centerpiece =="
$PY -m src.change_admin --level-preds outputs/metrics/uq_homo_preds.parquet \
      2>&1 | tee "$LOGDIR/p2_change_admin.log"

echo "== 2.6 cluster-scale ceiling + gap decomposition (for the contrast) =="
$PY -m src.ceiling \
    --level outputs/metrics/uq_both_preds.parquet \
    --delta outputs/metrics/delta_both_nn_time_preds.parquet \
      2>&1 | tee "$LOGDIR/p2_ceiling.log"

$PY -m src.paper_tables
echo "Phase 2 done. Centerpiece: outputs/plots/gap_decomposition.png"
