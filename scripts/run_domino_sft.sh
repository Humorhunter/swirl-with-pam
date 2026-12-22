#!/usr/bin/env bash
set -euo pipefail
mode="${1:?fdm or idm}"; shift
[[ "$mode" == fdm || "$mode" == idm ]] || exit 2
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_ROOT:?Set DATA_ROOT}" "${VAE_PATH:?Set VAE_PATH}"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -c 'import sys; assert sys.prefix.rstrip("/").split("/")[-1] == "swirl", "Activate the swirl virtual environment or set PYTHON_BIN"'
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$VAE_PATH:${PYTHONPATH:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/checkpoints}"
DOMINO_DATA_PATH="${DOMINO_DATA_PATH:-$REPO_ROOT/outputs/domino_sft/data/transitions.jsonl}"
phase="${PHASE:-smoke}"
if [[ "$mode" == fdm ]]; then
  export CUDA_VISIBLE_DEVICES="${FDM_GPUS:-0,1,2,3}"
  model="${FDM_MODEL_PATH:-cohort-rlwm/Liquid_V1_7B-pico-aurora-multiturn-iter1-sft_grpo_fdp-vidgen-option-1}"
  output="$OUTPUT_ROOT/domino_fdm_liquid7b/$phase"
  port="${FDM_PORT:-29611}"; config=fdm_liquid7b
  resume="${FDM_RESUME:-}"
  readiness="${FDM_READINESS_REPORT:-}"
  history="${FDM_HISTORY:-1}"; horizon="${FDM_HORIZON:-1}"
  adapter="${FDM_ADAPTER_PATH:-}"
else
  export CUDA_VISIBLE_DEVICES="${IDM_GPUS:-4}"
  model="${IDM_MODEL_PATH:?Set IDM_MODEL_PATH}"
  output="$OUTPUT_ROOT/domino_idm_2b/$phase"
  port="${IDM_PORT:-29612}"; config=idm_2b
  resume="${IDM_RESUME:-}"
  readiness="${IDM_READINESS_REPORT:-}"
  history=1; horizon=1
  adapter="${IDM_ADAPTER_PATH:-}"
fi
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-domino-$mode-$phase}"
IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
args=("$REPO_ROOT/scripts/sft_trajectory.py" --mode "$mode" --config "$REPO_ROOT/configs/domino_sft/$config.yaml"
      --model_path "$model" --data_path "$DOMINO_DATA_PATH" --output_dir "$output" --phase "$phase"
      --history "$history" --horizon "$horizon")
[[ -z "$resume" ]] || args+=(--resume "$resume")
[[ -z "$readiness" ]] || args+=(--readiness_report "$readiness")
[[ -z "$adapter" ]] || args+=(--adapter_path "$adapter")
if [[ "$phase" == smoke ]]; then
  exec "$PYTHON_BIN" "${args[@]}" "$@"
else
  exec "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node="${#gpus[@]}" --master_port="$port" "${args[@]}" "$@"
fi
