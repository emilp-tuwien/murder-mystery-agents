#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 100-run thesis batch driver (weekend run).
#
#   50 replicates x 2 conditions = 100 runs, real thesis parameters.
#   ~53 min/run; 2 conditions run in parallel -> ~44h wall-clock.
#
# Output: outputs/thesis-final-100/
# Log:    outputs/thesis-final-100/run.log
#
# RECOMMENDED: run inside tmux so it survives disconnects and you can reattach.
#   tmux new -s final100
#   ./run_final_100.sh
#   # detach: Ctrl-b then d      reattach later: tmux attach -t final100
#
# Or fully detached with nohup:
#   nohup ./run_final_100.sh > outputs/thesis-final-100-nohup.log 2>&1 &
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")"

PY=.venv/bin/python
CONFIG=configs/thesis-final-100.yaml
EXP_DIR=outputs/thesis-final-100
LOG="$EXP_DIR/run.log"

if [ ! -x "$PY" ]; then
  echo "ERROR: $PY not found. Activate/create the venv with deps first." >&2
  exit 1
fi

# Refuse to clobber a previous batch. Completed runs are precious (~44h).
if [ -d "$EXP_DIR/conditions" ]; then
  echo "WARNING: $EXP_DIR already has runs. Re-running will ADD fresh replicates" >&2
  echo "         (new timestamps), it will not resume the old ones." >&2
  read -r -p "Continue anyway? [y/N] " ans
  [ "$ans" = "y" ] || { echo "Aborted."; exit 1; }
fi

mkdir -p "$EXP_DIR"

echo "== Validating config =="
"$PY" experiments/runner.py --config "$CONFIG" --validate-only

echo "== Preflight: pinging LLM endpoint =="
BASE_URL=$(grep -E '^\s*base_url:' "$CONFIG" | head -1 | awk '{print $2}')
if ! curl -sf -m 10 "${BASE_URL}/models" >/dev/null; then
  echo "ERROR: LLM endpoint ${BASE_URL} not reachable. Start the server first." >&2
  exit 1
fi
echo "LLM endpoint OK: ${BASE_URL}"

START=$(date +%s)
echo "== Launching 100-run batch (2 conditions in parallel) at $(date) =="
echo "   Estimated finish: ~44h from now. Logging to $LOG"
"$PY" experiments/runner.py \
  --config "$CONFIG" \
  --max-workers 2 \
  2>&1 | tee "$LOG"

END=$(date +%s)
echo
echo "== Batch complete in $(( (END-START)/3600 ))h$(( ((END-START)%3600)/60 ))m =="
echo "  Usable runs : grep 'run_usable_for_thesis' -r $EXP_DIR/conditions/*/validation_summary.json"
echo "  Progress    : $EXP_DIR/progress_report.md"
echo "  Compare     : $EXP_DIR/condition_report.md"
echo "  Dataset     : $EXP_DIR/thesis_dataset/"
echo "  Baseline    : $EXP_DIR/condition_chance_baseline.csv"
