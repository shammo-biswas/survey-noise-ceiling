#!/usr/bin/env bash
# Fast end-to-end plumbing check (~15-25 min, mostly the tiny CNN runs).
# Run this first. It touches every module with
# tiny budgets; real numbers come from run_phase{0..3}.sh afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${SB_PYTHON:-python}
LOGDIR=outputs/logs; mkdir -p "$LOGDIR"

echo "== S1 index =="
$PY -m src.build_index

echo "== S2 label-only noise analysis (the go/no-go gate) =="
$PY -m src.estimate_s2                 # primary within-stratum s^2 -> s2_estimates.json
$PY -m src.pairing --mode repeated     # repeated pairs (for the validation overlay)
$PY -m src.estimate_s2                 # re-run to add the change ceiling now pairs exist
$PY -m src.repeated_surveys            # validation overlay plots

echo "== S3 features on a subsample is not supported -> run full later; "
echo "      instead check one npz loads =="
$PY - <<'EOF'
import pandas as pd
from src.utils import load_npz
idx = pd.read_parquet("outputs/index.parquet")
x = load_npz(idx.iloc[0]["npz_path"])
print("npz ok:", x.shape, x.dtype, "| clusters:", len(idx),
      "| split counts:", idx["split"].value_counts().to_dict())
EOF

echo "== S4 tiny UQ level runs (1 epoch, 512 clusters, all 4 variants) =="
for v in homo learned anchored both; do
  $PY -m src.train_uq --variant $v --epochs 1 --max-train 512 --batch-size 32
done

echo "== S5 tiny Delta run =="
$PY -m src.pairing --mode delta-nn
$PY -m src.train_delta --variant both --epochs 1 --max-train 256 --batch-size 16

echo "== S6 ceiling + aid sim + tables on the smoke outputs =="
$PY -m src.ceiling --level outputs/metrics/uq_both_preds.parquet \
                   --delta outputs/metrics/delta_both_nn_time_preds.parquet
$PY -m src.aid_allocation --preds outputs/metrics/uq_both_preds.parquet --names ours
$PY -m src.paper_tables

echo "SMOKE TEST PASSED (numbers are meaningless -- plumbing only)"
