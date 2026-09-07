#!/bin/bash
# 测试2: 7B 模型 + pico-banana + domino 混合数据 SFT（隔离数据集）
set -euo pipefail
export CUDA_VISIBLE_DEVICES=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"
DATA_ROOT=/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes

MODEL_PATH="$REPO_ROOT/models/Liquid_V1_7B"
SFT_DATA="${DATA_ROOT}/tokenized/trajectory_sft_v4"   # pico-banana + domino

deepspeed --master_port=$((29500 + RANDOM % 10000)) scripts/sft_trajectory.py \
    --model_path "$MODEL_PATH" \
    --data_path "$SFT_DATA" \
    --output_dir "$REPO_ROOT/rlwm-checkpoints/Liquid_7B-sft-mixed" \
    --num_epochs 50 \
    --max_train_samples 12000 \
    --max_val_samples 500 \
    --patience 5 \
    --batch_size 1 \
    --gradient_accumulation 8 \
    --lr 2e-5 \
    --max_length 6144 \
    --deepspeed_config "$REPO_ROOT/src/grpo/ds_config_zero2.json"
