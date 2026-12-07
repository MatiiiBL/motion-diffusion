#!/bin/bash
# Resumable overnight pipeline: dataset prep -> training -> eval -> viewer export.
#
#   scripts/overnight_train.sh                 run now (foreground), stop by $STOP_BY
#   scripts/overnight_train.sh status          last log lines, whether a run is alive
#
# Armed for Wed 2026-12-09 22:00 (stop by Thu 07:30) by the LaunchAgent in scripts/launchd/ (see README).
# Everything runs under `caffeinate -i` (no idle sleep) and `nice -n 10`. Safe to re-run:
# prep skips downloaded files, training resumes from runs/$RUN/last.pt, and the time budget
# derived from STOP_BY makes training checkpoint and exit before the deadline.
#
# Environment: RUN (main) STOP_BY ("YYYY-MM-DD HH:MM", default next 07:30) STEPS (150000)
#              DATA MAX_PER_CLASS (120) ONLY_ON ("YYYY-MM-DD": exit unless today is that date)
#              EVAL_SEEDS ("0 1 2") WAIT_FOR_JOBS (1; 0 = don't wait for other ML jobs, dry runs only)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || exit 1
RUN=${RUN:-main}
STEPS=${STEPS:-150000}
MAX_PER_CLASS=${MAX_PER_CLASS:-120}
PY=$REPO/.venv/bin/python
DATA=${DATA:-data/processed/cmu_actions.npz}
RUN_DIR=$REPO/runs/$RUN
LOG=$RUN_DIR/overnight.log
LOCK=$RUN_DIR/overnight.pid
mkdir -p "$RUN_DIR"
export PYTHONUNBUFFERED=1

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [overnight] $*" | tee -a "$LOG"; }

if [ "${1:-}" = status ]; then
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then echo "running (pid $(cat "$LOCK"))"; else echo "not running"; fi
  launchctl list 2>/dev/null | grep -q com.matias.motion-diffusion-overnight && echo "launchd agent loaded" || echo "launchd agent not loaded"
  tail -5 "$LOG" 2>/dev/null
  exit 0
fi

# launchd calendar jobs repeat yearly; ONLY_ON makes this a one-shot.
if [ -n "${ONLY_ON:-}" ] && [ "$(date +%Y-%m-%d)" != "$ONLY_ON" ]; then
  say "today is not $ONLY_ON; nothing to do"; exit 0
fi
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
  say "another run is alive (pid $(cat "$LOCK")); exiting"; exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# Keep the Mac awake for the whole script, released when we exit.
caffeinate -i -w $$ &

if [ -z "${STOP_BY:-}" ]; then
  if [ "$(date +%H%M)" -lt 0730 ]; then STOP_BY="$(date +%Y-%m-%d) 07:30"
  else STOP_BY="$(date -v+1d +%Y-%m-%d) 07:30"; fi
fi
DEADLINE=$(date -j -f "%Y-%m-%d %H:%M" "$STOP_BY" +%s) || { say "bad STOP_BY '$STOP_BY'"; exit 2; }
mins_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
say "start: run=$RUN steps=$STEPS stop_by='$STOP_BY' ($(mins_left) min)"

# One heavy job at a time on 16 GB: wait while another overnight ML job is running.
while [ "${WAIT_FOR_JOBS:-1}" != 0 ] && pgrep -f 'python[0-9.]* .*(run_sweep\.py|lerobot[-_]eval|finetune/train|-m motiondiff\.train)' >/dev/null; do
  [ "$(mins_left)" -lt 120 ] && { say "other heavy job still running and <2 h left; giving up for tonight"; exit 3; }
  say "another heavy job is running; waiting 10 min"; sleep 600
done

if [ ! -f "$DATA" ]; then
  say "preparing dataset (~500 CMU trials, cached in data/raw)"
  nice -n 10 "$PY" -m motiondiff.data.prepare --max-per-class "$MAX_PER_CLASS" --out "$DATA" >> "$LOG" 2>&1 \
    || { say "dataset prep failed; re-run to resume (downloads are cached)"; exit 4; }
fi

TRAIN_MIN=$(( $(mins_left) - 25 ))  # keep 25 min for eval + export
if [ "$TRAIN_MIN" -lt 10 ]; then say "not enough time left to train"; exit 5; fi
# Train; after a crash, resume from last.pt (up to 3 attempts) while >40 min remain.
for attempt in 1 2 3; do
  TRAIN_MIN=$(( $(mins_left) - 25 ))  # keep 25 min for eval + export
  say "training (attempt $attempt) for at most $TRAIN_MIN min"
  nice -n 10 "$PY" -m motiondiff.train --data "$DATA" --run "$RUN_DIR" --steps "$STEPS" --max-minutes "$TRAIN_MIN" >> "$LOG" 2>&1
  rc=$?
  say "train exited with $rc"
  [ "$rc" -eq 0 ] && break
  [ "$(mins_left)" -lt 40 ] && break
  sleep 30
done
# Evaluate whatever checkpoint exists, even after a crash, so the night is not wasted.
[ -f "$RUN_DIR/last.pt" ] || { say "no checkpoint to evaluate"; exit 6; }

say "evaluating (see EVAL_PLAN.md) and exporting"
for s in ${EVAL_SEEDS:-0 1 2}; do
  nice -n 10 "$PY" -m motiondiff.sample --ckpt "$RUN_DIR/last.pt" --eval --n-samples 256 --seed "$s" >> "$LOG" 2>&1 || say "eval seed $s failed"
done
nice -n 10 "$PY" -m motiondiff.sample --ckpt "$RUN_DIR/last.pt" --eval --n-samples 256 --guidance 1.0 >> "$LOG" 2>&1 || say "eval guidance 1.0 failed"
nice -n 10 "$PY" -m motiondiff.sample --ckpt "$RUN_DIR/last.pt" --export "$RUN_DIR/motions.json" \
  --export-per-class 3 --real-per-class 1 >> "$LOG" 2>&1 || say "export failed"
[ "$rc" -ne 0 ] && { say "training had failed (rc=$rc); results above are from the last checkpoint"; exit 6; }
say "done. Results: $RUN_DIR/eval_step*.json; viewer data: $RUN_DIR/motions.json (copy to web/motions.json)"
