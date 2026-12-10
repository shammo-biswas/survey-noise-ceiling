#!/usr/bin/env bash
# Phase 1 -- noise model + heteroscedastic level results.
# Prereq: phase 0 (index + norm stats). The go/no-go analysis (1.1-1.2) only
# needs the labels CSV and runs in minutes -- run it FIRST and inspect
# outputs/metrics/noise_floor.json before burning GPU time.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${SB_PYTHON:-python}
LOGDIR=outputs/logs; mkdir -p "$LOGDIR"
EPOCHS=${EPOCHS:-20}

echo "== 1.1 primary s^2 estimate (within-stratum, labels only) =="
$PY -m src.estimate_s2                           2>&1 | tee "$LOGDIR/p1_s2.log"

echo "== 1.2 repeated-survey pairs + validation overlay + change ceiling =="
$PY -m src.pairing --mode repeated               2>&1 | tee "$LOGDIR/p1_pairs.log"
$PY -m src.estimate_s2                            2>&1 | tee -a "$LOGDIR/p1_s2.log"
$PY -m src.repeated_surveys                       2>&1 | tee "$LOGDIR/p1_validation.log"
echo ">> INSPECT outputs/metrics/noise_floor.json (verdict must be GO) before continuing"

echo "== 1.3 loss-variant ablation (baselines 7,9 vs OURS) =="
for v in homo learned anchored both; do
  $PY -m src.train_uq --variant $v --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p1_uq_$v.log"
done

echo "== 1.4 MC-dropout + learned sigma (baseline 9) =="
$PY -m src.train_uq --variant learned --mc-dropout 30 --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p1_mcdo.log"

echo "== 1.5 deep ensembles (baseline 8): 4 extra seeds x {homo, both} =="
for s in 1 2 3 4; do
  $PY -m src.train_uq --variant homo --seed $s --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p1_homo_s$s.log"
  $PY -m src.train_uq --variant both --seed $s --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p1_both_s$s.log"
done
$PY -m src.ensembles --prefix uq_homo --seeds 42,1,2,3,4
$PY -m src.ensembles --prefix uq_both --seeds 42,1,2,3,4

echo "== 1.6 s^2 ablation: fixed s^2=1 (vs fitted prior) =="
$PY -m src.train_uq --variant both --s2-route fixed1 --epochs $EPOCHS \
      2>&1 | tee "$LOGDIR/p1_s2fixed1.log"

$PY -m src.paper_tables
echo "Phase 1 done."
