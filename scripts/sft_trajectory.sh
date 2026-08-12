#!/bin/bash
# ==============================================================================
# Gemma 2B Liquid SFT 训练脚本
# 数据: trajectory_sft (FDM+IDM prompt→action, 70K samples)
# 模型: models/Gemma_2B_Liquid (2.52B params, vocab 264192)
# 用法: bash scripts/sft_trajectory.sh
# ==============================================================================
set -euo pipefail

GPUS="${GPUS:-3}"
export CUDA_VISIBLE_DEVICES="$GPUS"
NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)

export WANDB_PROJECT="${WANDB_PROJECT:-liquid-sft-trajectory}"
# export WANDB_API_KEY="YOUR_WANDB_API_KEY"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"

DATA_ROOT=/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/Gemma_2B_Liquid}"
SFT_DATA="${DATA_ROOT}/tokenized/trajectory_sft"

BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
LR="${LR:-2e-5}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
DEBUG_FLAG=""
if [[ "${DEBUG:-0}" == "1" ]]; then
    DEBUG_FLAG="--debug"
fi

echo "=============================================="
echo "SFT Training: Gemma 2B Liquid"
echo "  Model:   $MODEL_PATH"
echo "  Data:    $SFT_DATA"
echo "  GPUs:    $GPUS ($NUM_GPUS cards)"
echo "  Epochs:  $NUM_EPOCHS"
echo "  BS:      $BATCH_SIZE x $GRAD_ACCUM accum"
echo "  LR:      $LR"
echo "=============================================="

if [[ "$NUM_GPUS" -eq 1 ]]; then
    # Single GPU: no deepspeed, no --deepspeed_config
    python scripts/sft_trajectory.py \
        --model_path "$MODEL_PATH" \
        --data_path "$SFT_DATA" \
        --output_dir "$REPO_ROOT/rlwm-checkpoints/Gemma_2B_Liquid-sft" \
        --num_epochs "$NUM_EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --gradient_accumulation "$GRAD_ACCUM" \
        --lr "$LR" \
        --max_length "$MAX_LENGTH" \
        $DEBUG_FLAG
else
    deepspeed scripts/sft_trajectory.py \
        --model_path "$MODEL_PATH" \
        --data_path "$SFT_DATA" \
        --output_dir "$REPO_ROOT/rlwm-checkpoints/Gemma_2B_Liquid-sft" \
        --num_epochs "$NUM_EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --gradient_accumulation "$GRAD_ACCUM" \
        --lr "$LR" \
        --max_length "$MAX_LENGTH" \
        --deepspeed_config "$REPO_ROOT/src/grpo/ds_config_zero2.json" \
        $DEBUG_FLAG
fi
