#!/bin/bash
# ==============================================================================
# 轨迹数据 GRPO 三体互推训练脚本（学生C/黄元涛）
#
# 流程: three_body_train.py 内部循环
#   for iteration in 1..N:
#     训 FDM (reward=IDM+PAM) → fdm_iter{N}/
#     训 IDM (reward=FDM+PAM) → idm_iter{N}/
#     训 PAM (reward=FDM+IDM) → pam_iter{N}/
#
# 数据: /DATA/.../tokenized/trajectory_{fdm,idm,pam}/
#
# 参数说明:
#   - CONTEXT_LEN / GEN_LEN 与 build_trajectory_data.py 一致 (3 / 2)
#   - NUM_ITERATIONS:  三体互推总循环轮数
#   - STEPS_PER_PHASE: 每个 phase 的训练步数 (小步快跑)
#   - CHUNK_SIZE:      每次生成几个 completion (越大越快, 越费显存)
# ==============================================================================

set -euo pipefail

# ---- 改卡改这里 (不会被环境变量覆盖) ----
TRAIN_GPUS=2,3
# ---- 改卡改这里 ----
export CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"
NUM_GPUS=$(echo "$TRAIN_GPUS" | tr ',' '\n' | wc -l)

export WANDB_PROJECT="${WANDB_PROJECT:-liquid-grpo-trajectory}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"

export DATASET_ROOT=/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes
CKPT_ROOT="${CKPT_ROOT:-$REPO_ROOT/rlwm-checkpoints}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/rlwm-checkpoints/Gemma_2B_Liquid-sft-v2/final}"

# ==============================================================================
# 可配置参数
# ==============================================================================
CONTEXT_LEN="${CONTEXT_LEN:-3}"
GEN_LEN="${GEN_LEN:-2}"
NUM_ITERATIONS="${NUM_ITERATIONS:-10}"
STEPS_PER_PHASE="${STEPS_PER_PHASE:-50}"
CHUNK_SIZE="${CHUNK_SIZE:-1}"   # batch=4 时必须 1，控制生成 logits 峰值显存
NUM_GENERATIONS="${NUM_GENERATIONS:-2}"  # >=2; per_device_batch * NUM_GPUS % NUM_GEN == 0

if (( CONTEXT_LEN + GEN_LEN > 8 )); then
    echo "错误: CONTEXT_LEN(${CONTEXT_LEN}) + GEN_LEN(${GEN_LEN}) > 8"
    exit 1
fi

WINDOWS_PER_RUN=$((8 - CONTEXT_LEN - GEN_LEN + 1))
echo "=============================================="
echo "三体互推 GRPO: Gemma 2B"
echo "  Model:       $MODEL_PATH"
echo "  GPUs:        $TRAIN_GPUS ($NUM_GPUS cards)"
echo "  Iterations:  $NUM_ITERATIONS"
echo "  Steps/phase: $STEPS_PER_PHASE"
echo "  Chunk:       $CHUNK_SIZE x $NUM_GENERATIONS gen"
echo "  Context:     $CONTEXT_LEN, Gen: $GEN_LEN"
echo "=============================================="

LAUNCHER="torchrun --nproc_per_node=$NUM_GPUS"
if [[ "$NUM_GPUS" -eq 1 ]]; then
    LAUNCHER="python"
fi

cd "$REPO_ROOT"
mkdir -p logs

echo "===== Three-Body Mutual Training ====="
$LAUNCHER src/grpo/three_body_train.py \
    --base_model_path ${MODEL_PATH} \
    --fdm_checkpoint ${CKPT_ROOT}/three_body_trajectory/fdm_iter0/final \
    --idm_checkpoint ${CKPT_ROOT}/three_body_trajectory/idm_iter0/final \
    --fdm_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_fdm/train/hf_dataset \
    --idm_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_idm/train/hf_dataset \
    --pam_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_pam/train/hf_dataset \
    --eval_dataset_path ${DATASET_ROOT}/tokenized/trajectory_fdm/val/hf_dataset \
    --output_dir ${CKPT_ROOT}/three_body_trajectory \
    --num_iterations ${NUM_ITERATIONS} \
    --steps_per_phase ${STEPS_PER_PHASE} \
    --chunk_size ${CHUNK_SIZE} \
    --num_generations ${NUM_GENERATIONS} \
    --learning_rate 1e-6 \
    --beta 0.04 \
    --gen_len ${GEN_LEN} \
    --per_device_batch_size 2 \
    --start_phase pam

echo "===== 训练完成 ====="
