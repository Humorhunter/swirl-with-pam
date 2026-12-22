#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FDM_GPUS="${FDM_GPUS:-0,1,2,3}" IDM_GPUS="${IDM_GPUS:-4}"
export FDM_PORT="${FDM_PORT:-29611}" IDM_PORT="${IDM_PORT:-29612}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"
for arg in "$@"; do
  case "$arg" in
    --output_dir*|--model_path*|--mode*|--resume*|--adapter_path*|--readiness_report*|--history*|--horizon*|--config*)
      echo "Use per-task environment variables or individual launchers for $arg" >&2; exit 2 ;;
  esac
done
"$PYTHON_BIN" - <<'PY'
import os, subprocess
f, i = os.environ['FDM_GPUS'].split(','), os.environ['IDM_GPUS'].split(',')
assert all(x.isdigit() for x in f+i), 'GPU lists must use physical numeric IDs'
assert all(str(int(x)) == x for x in f+i), 'GPU IDs must use canonical integers without leading zeros'
assert len(set(f+i)) == len(f+i), 'GPU lists overlap or contain duplicates'
assert os.environ['FDM_PORT'] != os.environ['IDM_PORT'], 'Ports must differ'
rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
free = {a.strip(): int(b.strip()) for a,b in (r.split(',') for r in rows.splitlines())}
for task, ids, minimum in [('FDM',f,int(os.getenv('FDM_MIN_FREE_MB','36000'))),('IDM',i,int(os.getenv('IDM_MIN_FREE_MB','20000')))]:
    for g in ids:
        assert g in free and free[g] >= minimum, f'{task} GPU {g}: needs {minimum} MiB free; available {free.get(g)}'
print('Validated GPU assignment:', {'FDM': f, 'IDM': i}, flush=True)
PY
logdir="$OUTPUT_ROOT/logs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$logdir"
# Independent children and state. Wait for both even when one fails.
bash "$REPO_ROOT/scripts/run_domino_fdm_sft.sh" "$@" > "$logdir/fdm.log" 2>&1 &
fdm_pid=$!
bash "$REPO_ROOT/scripts/run_domino_idm_sft.sh" "$@" > "$logdir/idm.log" 2>&1 &
idm_pid=$!
printf 'FDM PID=%s; IDM PID=%s; logs=%s\n' "$fdm_pid" "$idm_pid" "$logdir"
trap 'kill -TERM "$fdm_pid" "$idm_pid" 2>/dev/null || true' INT TERM
fdm_status=0; idm_status=0
wait "$fdm_pid" || fdm_status=$?
wait "$idm_pid" || idm_status=$?
printf '{"fdm_exit":%d,"idm_exit":%d}\n' "$fdm_status" "$idm_status" > "$logdir/status.json"
[[ "$fdm_status" == 0 && "$idm_status" == 0 ]]
