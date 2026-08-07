# 1. 确保在 swirl 根目录
cd ~/swirl

# 2. 设置环境变量
export PYTHONPATH="${PYTHONPATH:-}:$PWD:$PWD/src"
export STORAGE_PATH="${STORAGE_PATH:-$PWD}"
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29500}
# ... 其他环境变量 ...
EXPERIMENT_NAME="SFT_with_picobanana_fdp_1" # 保持和你之前的一致
export WANDB_NAME=$EXPERIMENT_NAME

# 3. 【关键步骤】明确指定要使用的 5 个 GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3,4

############################

torchrun --nproc_per_node=5 --nnodes=1 --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    src/train/sft.py \
    --model_size 7B \
    --model_name_or_path ${STORAGE_PATH}/models/Liquid_V1_7B \
    --torch_dtype bfloat16 \
    --use_flash_attention_2 True \
    --data_mixture "pico-banana-short-action-fdp:0.1" \
    --dataset_base_path "$STORAGE_PATH/datasets" \
    --validation_split 0.005 \
    --max_seq_length 4096 \
    --output_dir $STORAGE_PATH/rlwm-checkpoints/${EXPERIMENT_NAME} \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --max_grad_norm 1.0 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --logging_steps 10 \
    --eval_steps 500 \
    --save_steps 500 \
    --save_total_limit 5 \
    --eval_strategy steps \
    --save_strategy steps \
    --bf16 True \
    --gradient_checkpointing False \
    --dataloader_num_workers 4 \
    --report_to wandb \
    --seed 42 \
    --fsdp "full_shard auto_wrap" \
    --fsdp_config src/train/fsdp_config.json