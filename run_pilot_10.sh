#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 10-run thesis pilot driver.
#
#   5 replicates x 2 conditions = 10 runs, real thesis parameters
#   (6 rounds, 20 conversations/round). ~53 min/run; with 2 conditions run in
#   parallel the wall-clock time is roughly 5 x 53 min ~= 4.5 hours.
#
# Output: outputs/thesis-pilot-10/
# Log:    outputs/thesis-pilot-10/run.log
#
# Usage:
#   ./run_pilot_10.sh              # run in foreground (streams to console + log)
#   nohup ./run_pilot_10.sh &      # run detached; tail the log to watch
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")"

PY=.venv/bin/python
CONFIG=configs/thesis-pilot-10.yaml
EXP_DIR=outputs/thesis-pilot-10
LOG="$EXP_DIR/run.log"

if [ ! -x "$PY" ]; then
  echo "ERROR: $PY not found. Activate/create the venv with deps first." >&2
  exit 1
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

echo "== Launching batch (2 conditions in parallel) =="
echo "   Logging to $LOG"
# --max-workers 2 runs the two conditions concurrently; replicates within a
# condition still run sequentially. The runner writes the full analysis
# (condition_report, thesis_dataset, progress_report) at the end.
"$PY" experiments/runner.py \
  --config "$CONFIG" \
  --max-workers 2 \
  2>&1 | tee "$LOG"

echo
echo "== Batch complete. Key outputs =="
echo "  Progress : $EXP_DIR/progress_report.md"
echo "  Compare  : $EXP_DIR/condition_report.md"
echo "  Dataset  : $EXP_DIR/thesis_dataset/"
echo "  Baseline : $EXP_DIR/condition_chance_baseline.csv"
