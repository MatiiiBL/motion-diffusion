#!/usr/bin/env bash
# Resumable overnight run. NOT started automatically: run it yourself at night.
#
#   caffeinate -i scripts/overnight_train.sh            # default 7 h budget
#   HOURS=5 caffeinate -i scripts/overnight_train.sh
#
# Safe to re-run: data prep skips downloaded files, training resumes from
# runs/$RUN/last.pt, and the time budget makes it stop cleanly in the morning.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-main}
HOURS=${HOURS:-7}
STEPS=${STEPS:-150000}
MAX_PER_CLASS=${MAX_PER_CLASS:-120}
PY=${PY:-.venv/bin/python}
DATA=data/processed/cmu_actions.npz
mkdir -p "runs/$RUN"
LOG="runs/$RUN/overnight_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

echo "== $(date) run=$RUN hours=$HOURS steps=$STEPS"
START=$(date +%s)

if [ ! -f "$DATA" ]; then
  echo "== preparing dataset (downloads ~0.5-1 GB from mocap.cs.cmu.edu, cached in data/raw)"
  nice -n 10 "$PY" -m motiondiff.data.prepare --max-per-class "$MAX_PER_CLASS" --out "$DATA"
fi

ELAPSED_MIN=$(( ($(date +%s) - START) / 60 ))
TRAIN_MIN=$(( HOURS * 60 - ELAPSED_MIN - 15 ))  # keep 15 min for eval + export
echo "== training for at most $TRAIN_MIN min"
nice -n 5 "$PY" -m motiondiff.train --data "$DATA" --run "runs/$RUN" --steps "$STEPS" --max-minutes "$TRAIN_MIN"

echo "== evaluating"
nice -n 5 "$PY" -m motiondiff.sample --ckpt "runs/$RUN/last.pt" --eval --n-samples 256
nice -n 5 "$PY" -m motiondiff.sample --ckpt "runs/$RUN/last.pt" --export "runs/$RUN/motions.json" --export-per-class 3 --real-per-class 1
echo "== done $(date). Copy runs/$RUN/motions.json to web/motions.json to publish it in the viewer."
