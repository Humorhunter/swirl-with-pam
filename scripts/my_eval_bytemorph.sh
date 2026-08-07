#!/bin/bash
set -euo pipefail

# --- 1) 环境激活 ---
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  echo "[Error] 找不到 conda.sh: $HOME/miniconda3/etc/profile.d/conda.sh"
  exit 1
fi
conda activate swirl

# --- 2) 基础路径 ---
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 核心修改：确保 REPO_ROOT 和 REPO_ROOT/src 都在路径中
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src:${PYTHONPATH:-}"

# --- 3) 核心参数 ---
EXPERIMENT_NAME="SFT_with_picobanana_fdp_1/checkpoint-500"
STORAGE_PATH="$REPO_ROOT"

# --- 4) 自动推导路径 ---
MODEL_PATH="$STORAGE_PATH/rlwm-checkpoints/$EXPERIMENT_NAME"
DATASET_ROOT="$STORAGE_PATH/datasets/ByteMorph"
OUTPUT_DIR="$REPO_ROOT/outputs/bytemorph/$EXPERIMENT_NAME"
GEN_DIR="$OUTPUT_DIR/gen_image"
LOG_DIR="$OUTPUT_DIR/logs"
SPLIT_FILE="$DATASET_ROOT/data/test-00000-of-00001.parquet"
VAE_PATH="$STORAGE_PATH/vision_tokenizers/chameleon/"
GPT_EVALUATOR="gpt-4o"

# --- 5) 本地运行配置 ---
TOTAL_NODES=1
NODE_ID=0
MASTER_NODE=0
LOCAL_GPUS="${LOCAL_GPUS:-3}"

mkdir -p "$OUTPUT_DIR" "$GEN_DIR" "$LOG_DIR"

echo "Using GPU(s): $LOCAL_GPUS"
echo "Model Path: $MODEL_PATH"
echo "Dataset Root: $DATASET_ROOT"
echo "Split File: $SPLIT_FILE"

if [ ! -f "$SPLIT_FILE" ]; then
  echo "[Error] split parquet 不存在: $SPLIT_FILE"
  exit 1
fi

cd "$REPO_ROOT"

# 第一步：图像生成
python -m src.evaluation.bytemorph.gen_images_bytemorph \
  --model_path "$MODEL_PATH" \
  --dataset_root "$DATASET_ROOT" \
  --output_dir "$GEN_DIR" \
  --devices "$LOCAL_GPUS" \
  --shard_id "$NODE_ID" \
  --total_shards "$TOTAL_NODES" \
  --split_file "$SPLIT_FILE" \
  --vae_path "$VAE_PATH" \
  2>&1 | tee "$LOG_DIR/generation_local.log"

# 第二步：指标评测 (CLIP)
python -m src.evaluation.bytemorph.evaluate_bytemorph \
  --dataset_root "$DATASET_ROOT" \
  --generated_root "$GEN_DIR" \
  --split_file "$SPLIT_FILE" \
  --output_path "$OUTPUT_DIR/bytemorph_eval_metrics.json" \
  2>&1 | tee "$LOG_DIR/eval_clip.log"

# 第三步：GPT 评测（可选）
if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  python -m src.evaluation.bytemorph.evaluate_bytemorph_gpt \
    --dataset_root "$DATASET_ROOT" \
    --generated_root "$GEN_DIR" \
    --split_file "$SPLIT_FILE" \
    --model_name "$GPT_EVALUATOR" \
    --save_path "$OUTPUT_DIR/bytemorph_eval_metrics_gpt.json" \
    2>&1 | tee "$LOG_DIR/eval_gpt.log"
else
  echo "OPENAI_API_KEY not set; skipping GPT evaluation."
fi
