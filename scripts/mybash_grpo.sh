#!/bin/bash
#SBATCH --job-name=liquid-grpo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --gpus-per-node=8
#SBATCH --output=logs/slurm-%j.out
# #SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT:$REPO_ROOT/src"
export WANDB_PROJECT="${WANDB_PROJECT:-liquid-grpo}"
# export WANDB_API_KEY="YOUR_WANDB_API_KEY"
# export WANDB_HOST="https://api.wandb.ai"

# ---------- Environment Setup ----------
# Activate your environment before running, e.g.:
source ~/miniconda3/etc/profile.d/conda.sh && conda activate swirl
mkdir -p logs

# ---------- Single-node Setup (Modified for local execution) ----------
# Number of nodes and GPUs
NUM_NODES=1
NUM_GPUS_PER_NODE=$(nvidia-smi -L | wc -l)
TOTAL_PROCESSES=$((NUM_NODES * NUM_GPUS_PER_NODE))

# For single-node, these are not strictly necessary but set for completeness
MASTER_ADDR="localhost"
MASTER_PORT=29500
NODE_RANK=0

echo "--- RUNNING IN LOCAL MODE ---"
echo "MASTER_ADDR=$MASTER_ADDR"
echo "MASTER_PORT=$MASTER_PORT"
echo "NODE_RANK=$NODE_RANK"
echo "NUM_NODES=$NUM_NODES"
echo "NUM_GPUS_PER_NODE=$NUM_GPUS_PER_NODE"
echo "TOTAL_PROCESSES=$TOTAL_PROCESSES"

# ---------- Paths ----------
STORAGE_PATH="${STORAGE_PATH:-$REPO_ROOT}"
DATASET_ROOT="${DATASET_ROOT:-$STORAGE_PATH/datasets}"
CKPT_ROOT="${CKPT_ROOT:-$STORAGE_PATH/rlwm-checkpoints}" 
CKPT_PATH="${CKPT_PATH:-$CKPT_ROOT/SFT_with_picobanana_fdp_1/checkpoint-500}"
DS_CONFIG="src/grpo/ds_config_zero3.json"

# ----- CUDA ----
# export CUDA_VISIBLE_DEVICES=1,2,3

# # # # ---------- FDP Training ----------
RUN_NAME="GRPO_from_SFT_ckpt500"
# Simplified accelerate launch for single-node execution
accelerate launch \
    --gpu_ids "0,3" \
    --num_machines $NUM_NODES \
    --num_processes 2 \
    --use_deepspeed \
    --deepspeed_config_file $DS_CONFIG \
    --mixed_precision bf16 \
    src/grpo/train_grpo.py \
        --model_name_or_path ${CKPT_PATH} \
    --allow_self_reward True \
        --allow_self_reward True \
        --dataset_paths \
            ${DATASET_ROOT}/unsupervised-frames-ucf-kinetics-mit/tokenized_liquid_ucf_grpo \
        --output_dir ${CKPT_ROOT}/${RUN_NAME} \
        --learning_rate 1e-6 \
        --num_train_epochs 1 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --num_generations 4 \
        --chunk_size 2 \
        --gradient_checkpointing True \
        --bf16 True \
        --logging_steps 1 \
        --save_steps 100 \
        --report_to wandb \
        --run_name ${RUN_NAME} \
        --warmup_steps 100 \
        --lr_scheduler_type "cosine" \
        --beta 0.04 \

# # ## ---------- IDP ----------
RUN_NAME="GRPO_idp_from_SFT_ckpt500"
# Simplified accelerate launch for single-node execution
accelerate launch \
    --gpu_ids "0,3" \
    --num_machines $NUM_NODES \
    --num_processes 2 \
    --use_deepspeed \
    --deepspeed_config_file $DS_CONFIG \
    --mixed_precision bf16 \
    src/grpo_idp/train_grpo.py \
        --model_name_or_path ${CKPT_PATH} \
    --allow_self_reward True \
        --allow_self_reward True \
        --dataset_paths \
            ${DATASET_ROOT}/unsupervised-frames-ucf-kinetics-mit/tokenized_liquid_ucf_idp_grpo \
        --output_dir ${CKPT_ROOT}/${RUN_NAME} \
        --learning_rate 1e-6 \
        --num_train_epochs 1 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --num_generations 4 \
        --chunk_size 2 \
        --gradient_checkpointing True \
        --bf16 True \
        --logging_steps 1 \
        --save_steps 100 \
        --report_to wandb \
        --run_name ${RUN_NAME} \
        --warmup_steps 100 \
        --lr_scheduler_type "cosine" \
        --beta 0.04 \
