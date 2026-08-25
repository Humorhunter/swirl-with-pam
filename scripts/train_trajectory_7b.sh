#!/bin/bash
# ==============================================================================
# 三体互推 GRPO: 从 pico-banana SFT checkpoint 出发，在 domino 数据上训练
#
# 区别于 train_trajectory.sh: 使用 Liquid_V1_7B (7B) + pico-banana SFT,
# 模型已有 VQ token 生成能力，只需 GRPO 学 domino 物理规律。
# ==============================================================================
set -euo pipefail

# ---- 改卡改这里 ----
TRAIN_GPUS=2,3
# ---- 改卡改这里 ----
export CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NUM_GPUS=$(echo "$TRAIN_GPUS" | tr ',' '\n' | wc -l)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"

export DATASET_ROOT=/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes
CKPT_ROOT="${CKPT_ROOT:-$REPO_ROOT/rlwm-checkpoints}"

# pico-banana SFT checkpoint (Liquid_V1_7B, 已有 VQ 生成能力)
MODEL_PATH="${MODEL_PATH:-$CKPT_ROOT/SFT_with_picobanana_fdp_1/checkpoint-500}"

echo "=============================================="
echo "三体互推 GRPO: Liquid_V1_7B (pico-banana SFT)"
echo "  Model:  $MODEL_PATH"
echo "  GPUs:   $TRAIN_GPUS ($NUM_GPUS cards)"
echo "=============================================="

LAUNCHER="torchrun --nproc_per_node=$NUM_GPUS"
if [[ "$NUM_GPUS" -eq 1 ]]; then
    LAUNCHER="python"
fi

$LAUNCHER src/grpo/three_body_train.py \
    --base_model_path ${MODEL_PATH} \
    --fdm_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_fdm/train/hf_dataset \
    --idm_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_idm/train/hf_dataset \
    --pam_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_pam/train/hf_dataset \
    --eval_dataset_path ${DATASET_ROOT}/tokenized/trajectory_fdm/val/hf_dataset \
    --output_dir ${CKPT_ROOT}/three_body_7b \
    --num_iterations 10 \
    --steps_per_phase 50 \
    --chunk_size 1 \
    --num_generations 2 \
    --learning_rate 1e-6 \
    --beta 0.04 \
    --gen_len 2 \
    --per_device_batch_size 1

echo "===== 训练完成 ====="