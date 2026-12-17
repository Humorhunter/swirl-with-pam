#!/bin/bash
# ==============================================================================
# 轨迹数据 GRPO 训练脚本（学生C/黄元涛）
#
# 数据: /DATA/.../tokenized/trajectory_{fdm,idm,pam}/
#
# 说明:
#   - CONTEXT_LEN: 上下文帧数（窗口里的历史观测数）
#   - GEN_LEN:     未来帧数（FDM 生成多少帧 = GEN_LEN × 1024 token）
#   - 二者必须与 build_trajectory_data.py 构建数据时的参数一致！
#   - 不再假设每个 run 只有 8 条 transition；窗口数由数据实际长度决定。
#   - PAM: 需用 three_body_train.py（原脚本无 PAM 支持）
#
# 注意: 新环境 GLIBC 2.35 + flash_attn 2.7.4.post1 已正常。
# 模型已从 Liquid_V1_7B (8.56B) 替换为 Gemma 2B (2.52B, vocab 264192)。
# GRPO 前需要先跑 SFT: bash scripts/sft_trajectory.sh
# ==============================================================================

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4}"

export WANDB_PROJECT="${WANDB_PROJECT:-liquid-grpo-trajectory}"
# export WANDB_API_KEY="YOUR_WANDB_API_KEY"
# export WANDB_HOST="https://api.wandb.ai"

# 数据根路径写死，不读外部环境变量！
# 原因: 之前 shell 里 export 了错误的 DATASET_ROOT=/home/huangyt24-srt/swirl/datasets，
#       导致 ${DATASET_ROOT:-...} 默认值被覆盖、加载到不存在的路径。
export DATASET_ROOT=/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"

CKPT_ROOT="${CKPT_ROOT:-$REPO_ROOT/rlwm-checkpoints}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/rlwm-checkpoints/Gemma_2B_Liquid-sft/final}"
FDM_REWARD_PATH="${FDM_REWARD_PATH:-$MODEL_PATH}"
IDM_REWARD_PATH="${IDM_REWARD_PATH:-$MODEL_PATH}"
REF_PATH="${REF_PATH:-$MODEL_PATH}"

# ==============================================================================
# 可配置参数（改这里即可，无需改下面的命令）
# ==============================================================================
CONTEXT_LEN="${CONTEXT_LEN:-3}"   # 上下文帧数
GEN_LEN="${GEN_LEN:-2}"           # 未来生成帧数（窗口长度由数据构建器决定）
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEED="${SEED:-42}"

echo "=============================================="
echo "训练配置: CONTEXT_LEN=${CONTEXT_LEN}, GEN_LEN=${GEN_LEN}"
echo "窗口数由 build_trajectory_data.py 的输出决定。"
echo "=============================================="

mkdir -p logs

# ==============================================================================
# 1. FDM 训练 — 给定 CONTEXT_LEN 帧历史+动作，预测 GEN_LEN 帧未来
# ==============================================================================
echo "===== [1/3] FDM 训练 (trajectory_fdm, gen_len=${GEN_LEN}) ====="
RUN_NAME=Liquid_V1_7B-trajectory-fdm-ctx${CONTEXT_LEN}-gen${GEN_LEN}-seed${SEED}
python src/grpo/train_grpo.py \
    --model_name_or_path ${MODEL_PATH} \
    --reward_model_path ${IDM_REWARD_PATH} \
    --ref_model_path ${REF_PATH} \
    --dataset_paths \
        ${DATASET_ROOT}/tokenized/trajectory_fdm/train/hf_dataset \
    --eval_dataset_path ${DATASET_ROOT}/tokenized/trajectory_fdm/val/hf_dataset \
    --output_dir ${CKPT_ROOT}/${RUN_NAME} \
    --gen_len ${GEN_LEN} \
    --seed ${SEED} \
    --learning_rate 1e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --num_generations ${NUM_GENERATIONS} \
    --chunk_size 1 \
    --gradient_checkpointing True \
    --bf16 True \
    --logging_steps 1 \
    --save_steps 50 \
    --warmup_steps 20 \
    --lr_scheduler_type "cosine" \
    --beta 0.04 \
    --report_to wandb \
    --run_name ${RUN_NAME}

# ==============================================================================
# 2. IDM 训练 — 给定 CONTEXT_LEN+GEN_LEN 帧观测，预测 GEN_LEN 条动作
#    （IDM 是文本生成，gen_len 不参与，无需传）
# ==============================================================================
echo "===== [2/3] IDM 训练 (trajectory_idm) ====="
RUN_NAME=Liquid_V1_7B-trajectory-idm-ctx${CONTEXT_LEN}-gen${GEN_LEN}-seed${SEED}
python src/grpo_idp/train_grpo.py \
    --model_name_or_path ${MODEL_PATH} \
    --reward_model_path ${FDM_REWARD_PATH} \
    --ref_model_path ${REF_PATH} \
    --dataset_paths \
        ${DATASET_ROOT}/tokenized/trajectory_idm/train/hf_dataset \
    --eval_dataset_path ${DATASET_ROOT}/tokenized/trajectory_idm/val/hf_dataset \
    --output_dir ${CKPT_ROOT}/${RUN_NAME} \
    --seed ${SEED} \
    --learning_rate 1e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --num_generations ${NUM_GENERATIONS} \
    --chunk_size 1 \
    --gradient_checkpointing True \
    --bf16 True \
    --logging_steps 1 \
    --save_steps 50 \
    --warmup_steps 20 \
    --lr_scheduler_type "cosine" \
    --beta 0.04 \
    --report_to wandb \
    --run_name ${RUN_NAME}

# ==============================================================================
# 3. 三体互推训练（可选）— FDM + IDM + PAM 轮流 GRPO
#    需先预处理 trajectory_pam 数据（three_body_train.py 已支持）
# ==============================================================================
# echo "===== [3/3] 三体互推训练 ====="
# python src/grpo/three_body_train.py \
#     --base_model_path ${MODEL_PATH} \
#     --fdm_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_fdm/train/hf_dataset \
#     --idm_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_idm/train/hf_dataset \
#     --pam_dataset_paths ${DATASET_ROOT}/tokenized/trajectory_pam/train/hf_dataset \
#     --num_iterations 3 \
#     --steps_per_phase 100 \
#     --output_dir ${CKPT_ROOT}/three_body_trajectory

echo "===== 训练流程示例完毕 ====="
