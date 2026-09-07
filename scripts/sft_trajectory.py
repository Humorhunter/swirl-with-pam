#!/usr/bin/env python3
"""
简化版 SFT 训练脚本 — 用于 Gemma 2B Liquid 模型的 domino 数据微调。
替代原多节点 FSDP 方案，单节点 5×A100 即可运行。

用法:
  python scripts/sft_trajectory.py \
      --model_path models/Gemma_2B_Liquid \
      --data_path $DATA/tokenized/trajectory_sft \
      --output_dir rlwm-checkpoints/Gemma_2B_Liquid-sft \
      --num_epochs 3 \
      --batch_size 4 \
      --gradient_accumulation 2 \
      --lr 2e-5
"""
import argparse
import json
import math
import os
import sys

import deepspeed
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)
from datasets import load_from_disk
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/Gemma_2B_Liquid")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="rlwm-checkpoints/Gemma_2B_Liquid-sft")
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--max_train_samples", type=int, default=2400,
                        help="Limit training samples per epoch (0=use all)")
    parser.add_argument("--max_val_samples", type=int, default=500,
                        help="Limit validation samples (0=use all)")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stop if val_loss doesn't improve for N epochs")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=1500)
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Max sequence length (pad/truncate)")
    parser.add_argument("--wandb_project", type=str, default="liquid-sft-trajectory")
    parser.add_argument("--debug", action="store_true", help="Limit to 100 samples for debug")
    parser.add_argument("--deepspeed_config", type=str, default=None,
                        help="Path to DeepSpeed config JSON")
    # Allow deepspeed launcher args
    parser.add_argument("--local_rank", type=int, default=None, help="local rank from deepspeed")
    return parser.parse_args()


def collate_fn(batch, pad_token_id):
    input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
    labels = [torch.tensor(x["labels"], dtype=torch.long) for x in batch]

    padded_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    attention_mask = (padded_ids != pad_token_id).long()

    return {
        "input_ids": padded_ids,
        "labels": padded_labels,
        "attention_mask": attention_mask,
    }


def save_model_best(args, model_engine, model, tokenizer, is_main):
    """Save best model in HuggingFace format. All ranks must call this."""
    hf_path = os.path.join(args.output_dir, "best")
    try:
        unwrapped = model_engine.module if model_engine is not None else model
        # All ranks gather the state dict (NCCL operation)
        state_dict = unwrapped.state_dict()
        if is_main:
            os.makedirs(hf_path, exist_ok=True)
            torch.save(state_dict, os.path.join(hf_path, "pytorch_model.bin"))
            unwrapped.config.save_pretrained(hf_path)
            tokenizer.save_pretrained(hf_path)
            print(f"  Best model saved to {hf_path}", flush=True)
    except Exception as e:
        if is_main:
            print(f"  [WARN] Best save failed: {e}", flush=True)


def save_model_final(args, model_engine, model, tokenizer, is_main):
    """Save model in HuggingFace format. All ranks must call this."""
    hf_path = os.path.join(args.output_dir, "final")
    try:
        unwrapped = model_engine.module if model_engine is not None else model
        state_dict = unwrapped.state_dict()
        if is_main:
            os.makedirs(hf_path, exist_ok=True)
            unwrapped.save_pretrained(hf_path)
            tokenizer.save_pretrained(hf_path)
            print(f"  Saved HF model to {hf_path}", flush=True)
    except Exception as e:
        if is_main:
            print(f"  [WARN] HF save failed: {e}", flush=True)


def main():
    args = parse_args()

    # DeepSpeed handles distributed init, local_rank is set by launcher
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    global_rank = int(os.environ.get("RANK", 0))
    is_main = (global_rank == 0)

    set_seed(args.seed)
    device = torch.device(f"cuda:{local_rank}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id

    # Model
    if is_main:
        print(f"Loading model from {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        use_cache=False,
        low_cpu_mem_usage=True,
    )
    model.resize_token_embeddings(264192)
    model.gradient_checkpointing_enable()
    model = model.to(device)

    if is_main:
        params_b = sum(p.numel() for p in model.parameters()) / 1e9
        print(f"Model params: {params_b:.2f}B")

    # Dataset
    if is_main:
        print(f"Loading dataset from {args.data_path}")
    dataset = load_from_disk(args.data_path)
    if args.debug:
        dataset = dataset.select(range(min(100, len(dataset))))

    # Split 90/10 train/val
    ds_split = dataset.train_test_split(test_size=0.1, seed=args.seed)
    train_ds = ds_split["train"]
    val_ds = ds_split["test"]

    if args.max_train_samples > 0 and len(train_ds) > args.max_train_samples:
        train_ds = train_ds.shuffle(seed=args.seed).select(range(args.max_train_samples))

    if args.max_val_samples > 0 and len(val_ds) > args.max_val_samples:
        val_ds = val_ds.shuffle(seed=args.seed).select(range(args.max_val_samples))

    if world_size > 1:
        train_ds = train_ds.shard(num_shards=world_size, index=global_rank)
        val_ds = val_ds.shard(num_shards=world_size, index=global_rank)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id),
        num_workers=0,
        pin_memory=False,
    )

    if is_main:
        print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
        print(f"Batch size: {args.batch_size}, Grad accum: {args.gradient_accumulation}")
        print(f"Effective batch: {args.batch_size * args.gradient_accumulation * world_size}")

    # Optimizer: Adafactor saves ~15GB vs AdamW (no momentum states)
    from transformers.optimization import Adafactor
    optimizer = Adafactor(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        scale_parameter=False,
        relative_step=False,
    )

    # DeepSpeed engine
    total_steps = math.ceil(len(train_loader) / args.gradient_accumulation) * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    if args.deepspeed_config:
        if is_main:
            print(f"Initializing DeepSpeed with {args.deepspeed_config}")
        with open(args.deepspeed_config) as f:
            ds_config = json.load(f)
        ds_config["train_micro_batch_size_per_gpu"] = args.batch_size
        ds_config["gradient_accumulation_steps"] = args.gradient_accumulation
        ds_config["train_batch_size"] = args.batch_size * args.gradient_accumulation * world_size
        ds_config["gradient_clipping"] = args.max_grad_norm
        ds_config["zero_optimization"]["stage"] = 2

        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            config_params=ds_config,
            model_parameters=model.parameters(),
        )
    else:
        model_engine = None

    # Wandb
    if is_main:
        try:
            import wandb
            wandb.init(project=args.wandb_project, name=os.path.basename(args.output_dir))
        except ImportError:
            pass

    os.makedirs(args.output_dir, exist_ok=True)

    # Training loop
    global_step = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(args.num_epochs):
        if is_main:
            print(f"\n=== Epoch {epoch+1}/{args.num_epochs} ===")

        model.train()

        micro_step = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not is_main)
        for batch in pbar:
            micro_step += 1
            batch = {k: v.to(device) for k, v in batch.items()}

            # Truncate from start to keep action labels at the end
            if batch["input_ids"].size(1) > args.max_length:
                batch["input_ids"] = batch["input_ids"][:, -args.max_length:]
                batch["labels"] = batch["labels"][:, -args.max_length:]
                batch["attention_mask"] = batch["attention_mask"][:, -args.max_length:]

            active_model = model_engine if model_engine is not None else model
            outputs = active_model(**batch)
            loss = outputs.loss

            if model_engine is not None:
                model_engine.backward(loss)
                model_engine.step()
            else:
                loss.backward()
                if micro_step % args.gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            # Logging at accumulation boundaries
            is_boundary = (model_engine is None and micro_step % args.gradient_accumulation == 0) or \
                          (model_engine is not None and model_engine.is_gradient_accumulation_boundary())

            if is_boundary:
                global_step += 1
                if model_engine is not None:
                    current_lr = model_engine.get_lr()[0] if hasattr(model_engine, 'get_lr') else args.lr
                else:
                    current_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{current_lr:.2e}"})

                if is_main and global_step % args.log_interval == 0:
                    try:
                        wandb.log({
                            "train/loss": loss.item(),
                            "train/lr": current_lr,
                            "train/step": global_step,
                        })
                    except Exception:
                        pass

                if global_step % args.save_interval == 0 and global_step > 0:
                    # DeepSpeed save (all ranks participate via NCCL)
                    if model_engine is not None:
                        ds_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        model_engine.save_checkpoint(ds_path)
                        if is_main:
                            tokenizer.save_pretrained(ds_path)
                            print(f"  Saved DS checkpoint to {ds_path}", flush=True)
                    # Also save HuggingFace format to final/ (overwrites)
                    save_model_final(args, model_engine, model, tokenizer, is_main)

        # End of epoch — validation (all ranks), then save
        model.eval()
        val_losses = []
        val_loader = DataLoader(
            val_ds, batch_size=1, shuffle=False,
            collate_fn=lambda b: collate_fn(b, pad_token_id),
        )
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val epoch {epoch+1}", disable=not is_main):
                if batch["input_ids"].size(1) > args.max_length:
                    batch = {k: v[:, -args.max_length:].to(device) for k, v in batch.items()}
                else:
                    batch = {k: v.to(device) for k, v in batch.items()}
                if model_engine is not None:
                    out = model_engine.module(**batch)
                else:
                    out = model(**batch)
                val_losses.append(out.loss.item())

        # Gather val losses from all ranks
        if world_size > 1:
            local_loss = torch.tensor([sum(val_losses), len(val_losses)], device=device, dtype=torch.float32)
            torch.distributed.all_reduce(local_loss)
            avg_val_loss = (local_loss[0] / local_loss[1]).item()
        else:
            avg_val_loss = sum(val_losses) / len(val_losses)

        if is_main:
            print(f"  Val loss: {avg_val_loss:.4f}")
            try:
                wandb.log({"val/loss": avg_val_loss, "val/epoch": epoch})
            except Exception:
                pass

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= args.patience:
                print(f"\nEarly stop: val_loss didn't improve for {args.patience} epochs")
                early_stop = True
            else:
                early_stop = False
        else:
            early_stop = False

        # Broadcast early stop to all ranks (all ranks are at the same point now)
        if world_size > 1:
            early_stop_tensor = torch.tensor([int(early_stop)], device=device)
            torch.distributed.broadcast(early_stop_tensor, src=0)
            early_stop = bool(early_stop_tensor.item())

        # Epoch-end HuggingFace save (all ranks must participate in NCCL all_gather)
        save_model_final(args, model_engine, model, tokenizer, is_main)
        model.train()

        if early_stop:
            if is_main:
                print("Early stopping.")
            break

    # Save final (all ranks participate)
    save_model_final(args, model_engine, model, tokenizer, is_main)
    if is_main:
        print(f"\nTraining complete. Final model saved.")
        try:
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
