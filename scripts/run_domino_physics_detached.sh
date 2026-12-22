#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env.domino.local ]]; then source .env.domino.local; fi
: "${PYTHON_BIN:?Set PYTHON_BIN to the swirl virtual environment Python}"
: "${DATA_ROOT:?Set DATA_ROOT}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
out="${PHYSICS_OUTPUT_DIR:-outputs/domino_physics_schema_v1_2}"
mkdir -p "$out"
if [[ "${1:-}" == --worker ]]; then
  shift
  exec >>"$out/pipeline.log" 2>&1
  trap 'code=$?; printf "%s\n" "$code" > "$out/worker_exit_$$.txt"' EXIT
  "$PYTHON_BIN" -u scripts/build_domino_physics.py --data-root "$DATA_ROOT" --output-dir "$out" "$@"
  exit $?
fi
session="domino-physics-$(basename "$out" | tr -c '[:alnum:]_-' '_')"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Already running: $session"
  exit 0
fi
printf -v worker '%q ' bash "$PWD/scripts/run_domino_physics_detached.sh" --worker "$@"
tmux new-session -d -s "$session" -c "$PWD" "PHYSICS_OUTPUT_DIR=$(printf '%q' "$out") $worker"
printf '%s\n' "$session" > "$out/tmux_session.txt"
echo "Detached CPU job: $session"
echo "Log: $out/pipeline.log"
echo "Status: $out/status.json"
