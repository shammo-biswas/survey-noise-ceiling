#!/usr/bin/env bash
# Single orchestrator: runs phases 0 -> 1 -> 2 -> 3 SEQUENTIALLY.
# Each phase depends on the previous one's outputs, so they must NOT be
# launched in parallel (and only one job should use the GPU at a time).
#
# Launch ONE background job only:
#   nohup bash scripts/run_pipeline.sh > outputs/logs/pipeline.log 2>&1 &
#   tail -f outputs/logs/pipeline.log      # watch progress
#
# Resume from a later phase (if an earlier one already finished):
#   START_PHASE=1 nohup bash scripts/run_pipeline.sh > outputs/logs/pipeline.log 2>&1 &
#
# Stop cleanly:  pkill -f run_pipeline ; pkill -f 'src\.'
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
START_PHASE=${START_PHASE:-0}

banner() { echo; echo "############################################################"; \
           echo "# $1  ($(date '+%F %T'))"; \
           echo "############################################################"; }

need() {  # need <file> <hint>
  if [ ! -e "$1" ]; then
    echo "FATAL: missing prerequisite '$1' -- $2" >&2; exit 1; fi
}

if [ "$START_PHASE" -le 0 ]; then
  banner "PHASE 0 -- benchmark foundation"
  bash scripts/run_phase0.sh
fi

if [ "$START_PHASE" -le 1 ]; then
  banner "PHASE 1 -- noise model + UQ level"
  need outputs/features.parquet "run phase 0 first"
  need outputs/band_norm_stats.json "run phase 0 first"
  bash scripts/run_phase1.sh
fi

if [ "$START_PHASE" -le 2 ]; then
  banner "PHASE 2 -- change task + gap decomposition"
  need outputs/models/uq_both_asset_index.pt "phase 1 must produce the uq_both ckpt"
  need outputs/s2_estimates.json "phase 1 must produce s2 estimates"
  bash scripts/run_phase2.sh
fi

if [ "$START_PHASE" -le 3 ]; then
  banner "PHASE 3 -- policy sim + ablations + final tables"
  need outputs/metrics/uq_both_preds.parquet "phase 1 must produce uq_both preds"
  bash scripts/run_phase3.sh
fi

banner "PIPELINE COMPLETE"
echo "Key outputs:"
echo "  outputs/metrics/baseline_summary.csv   (ResNet-18 test r2 ~ 0.67 sanity)"
echo "  outputs/metrics/noise_floor.json       (go/no-go verdict, ceilings)"
echo "  outputs/metrics/table1_level.csv       (level UQ leaderboard)"
echo "  outputs/metrics/table3_delta.csv       (change task)"
echo "  outputs/plots/gap_decomposition.png    (centerpiece figure)"
