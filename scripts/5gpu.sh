#!/bin/bash
# Five-GPU trajectory GRPO training with DeepSpeed ZeRO-3 CPU offload and W&B.
# Keeps the original experiment settings: 1 epoch, 4 generations, gen_len=2.

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4}"

# W&B authentication is read from `wandb login` (~/.netrc). Do not hard-code keys.
export WANDB_PROJECT="${WANDB_PROJECT:-swirl-trajectory-cluster43}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"
export WANDB_HOST="${WANDB_HOST:-$WANDB_BASE_URL}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_WATCH="${WANDB_WATCH:-false}"
export WANDB_LOG_MODEL="${WANDB_LOG_MODEL:-false}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-training}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-trajectory-5gpu-zero3}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"

DATASET_ROOT="${DATASET_ROOT:-/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes}"
CKPT_ROOT="${CKPT_ROOT:-$REPO_ROOT/rlwm-checkpoints}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/Liquid_V1_7B}"
DS_CONFIG="${DS_CONFIG:-$REPO_ROOT/src/grpo/ds_config_zero3_offload.json}"

CONTEXT_LEN="${CONTEXT_LEN:-3}"
GEN_LEN="${GEN_LEN:-2}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
NUM_PROCESSES="${NUM_PROCESSES:-5}"

if (( CONTEXT_LEN + GEN_LEN > 8 )); then
    echo "ERROR: CONTEXT_LEN(${CONTEXT_LEN}) + GEN_LEN(${GEN_LEN}) > 8"
    exit 1
fi

for required_path in "$MODEL_PATH" "$DATASET_ROOT" "$DS_CONFIG"; do
    if [[ ! -e "$required_path" ]]; then
        echo "ERROR: missing path: $required_path"
        exit 1
    fi
done

mkdir -p "$CKPT_ROOT" logs "$REPO_ROOT/wandb"
export WANDB_DIR="${WANDB_DIR:-$REPO_ROOT/wandb}"

log() {
    echo "[$(date '+%F %T')] $*"
}

trap 'rc=$?; echo "[$(date "+%F %T")] Script exit code: $rc"' EXIT

WINDOWS_PER_RUN=$((8 - CONTEXT_LEN - GEN_LEN + 1))
log "Host: $(hostname)"
log "Git commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
log "CONTEXT_LEN=$CONTEXT_LEN GEN_LEN=$GEN_LEN NUM_GENERATIONS=$NUM_GENERATIONS"
log "GRAD_ACCUM=$GRAD_ACCUM NUM_PROCESSES=$NUM_PROCESSES WINDOWS_PER_RUN=$WINDOWS_PER_RUN"
log "MODEL_PATH=$MODEL_PATH"
log "DATASET_ROOT=$DATASET_ROOT"
log "CKPT_ROOT=$CKPT_ROOT"
log "WANDB_PROJECT=$WANDB_PROJECT WANDB_RUN_GROUP=$WANDB_RUN_GROUP"
python -c "import torch, flash_attn, wandb; print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'flash_attn=', flash_attn.__version__, 'wandb=', wandb.__version__)"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true

# 1. FDM: context observations/actions -> GEN_LEN future frames.
RUN_NAME="Liquid_V1_7B-trajectory-fdm-ctx${CONTEXT_LEN}-gen${GEN_LEN}-5gpu-zero3"
log "Starting FDM run: $RUN_NAME"
FDM_START=$SECONDS
accelerate launch \
    --num_processes "$NUM_PROCESSES" \
    --num_machines 1 \
    --use_deepspeed \
    --deepspeed_config_file "$DS_CONFIG" \
    --mixed_precision bf16 \
    src/grpo/train_grpo.py \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_paths "$DATASET_ROOT/tokenized/trajectory_fdm/train/hf_dataset" \
    --eval_dataset_path "$DATASET_ROOT/tokenized/trajectory_fdm/val/hf_dataset" \
    --output_dir "$CKPT_ROOT/$RUN_NAME" \
    --gen_len "$GEN_LEN" \
    --learning_rate 1e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --num_generations "$NUM_GENERATIONS" \
    --chunk_size 1 \
    --gradient_checkpointing True \
    --bf16 True \
    --logging_steps 1 \
    --save_steps 50 \
    --warmup_steps 20 \
    --lr_scheduler_type cosine \
    --beta 0.04 \
    --report_to wandb \
    --run_name "$RUN_NAME"
log "FDM finished; elapsed_seconds=$((SECONDS - FDM_START))"

# 2. IDM: observations -> actions.
RUN_NAME="Liquid_V1_7B-trajectory-idm-ctx${CONTEXT_LEN}-gen${GEN_LEN}-5gpu-zero3"
log "Starting IDM run: $RUN_NAME"
IDM_START=$SECONDS
accelerate launch \
    --num_processes "$NUM_PROCESSES" \
    --num_machines 1 \
    --use_deepspeed \
    --deepspeed_config_file "$DS_CONFIG" \
    --mixed_precision bf16 \
    src/grpo_idp/train_grpo.py \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_paths "$DATASET_ROOT/tokenized/trajectory_idm/train/hf_dataset" \
    --eval_dataset_path "$DATASET_ROOT/tokenized/trajectory_idm/val/hf_dataset" \
    --output_dir "$CKPT_ROOT/$RUN_NAME" \
    --learning_rate 1e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --num_generations "$NUM_GENERATIONS" \
    --chunk_size 1 \
    --gradient_checkpointing True \
    --bf16 True \
    --logging_steps 1 \
    --save_steps 50 \
    --warmup_steps 20 \
    --lr_scheduler_type cosine \
    --beta 0.04 \
    --report_to wandb \
    --run_name "$RUN_NAME"
log "IDM finished; elapsed_seconds=$((SECONDS - IDM_START))"
log "FDM + IDM one-epoch workflow finished"
