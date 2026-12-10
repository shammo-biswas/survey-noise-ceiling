#!/usr/bin/env bash
# Extract all 6 SustainBench archives into $SB_RAW_DIR/extracted (default data/extracted).
# Safe to re-run: an archive is skipped if its .done marker exists.
set -u
RAW=${SB_RAW_DIR:-data}
OUT=$RAW/extracted
LOG=$RAW/extract_all.log
mkdir -p "$OUT"

echo "==== extraction started $(date) ====" >> "$LOG"
for a in "$RAW"/dhs_*.tar.gz; do
  name=$(basename "$a")
  marker="$OUT/.${name}.done"
  if [ -f "$marker" ]; then
    echo "skip $name (already done)" >> "$LOG"
    continue
  fi
  echo "[$(date +%H:%M:%S)] extracting $name ..." >> "$LOG"
  if tar -xzf "$a" -C "$OUT"; then
    touch "$marker"
    echo "[$(date +%H:%M:%S)] done $name" >> "$LOG"
  else
    echo "[$(date +%H:%M:%S)] FAILED $name" >> "$LOG"
  fi
done
echo "==== extraction finished $(date) ; npz count: $(find "$OUT" -name '*.npz' | wc -l) ====" >> "$LOG"
