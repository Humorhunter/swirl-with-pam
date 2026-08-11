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
import math
import os
import sys

import torch
import torch.distributed as dist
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
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--max_length", type=int, default=10240,
                        help="Max sequence length (pad/truncate)")
    parser.add_argument("--wandb_project", type=str, default="liquid-sft-trajectory")
    parser.add_argument("--debug", action="store_true", help="Limit to 100 samples for debug")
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


def setup_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        global_rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        return local_rank, global_rank, world_size
    else:
        return 0, 0, 1


def main():
    args = parse_args()
    local_rank, global_rank, world_size = setup_distributed()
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
    model.train()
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

    if world_size > 1:
        train_ds = train_ds.shard(num_shards=world_size, index=global_rank)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id),
        num_workers=2,
        pin_memory=True,
    )

    if is_main:
        print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
        print(f"Batch size: {args.batch_size}, Grad accum: {args.gradient_accumulation}")
        print(f"Effective batch: {args.batch_size * args.gradient_accumulation * world_size}")

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    total_steps = math.ceil(len(train_loader) / args.gradient_accumulation) * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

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

    for epoch in range(args.num_epochs):
        if is_main:
            print(f"\n=== Epoch {epoch+1}/{args.num_epochs} ===")

        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not is_main)
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}

            # Truncate from start to keep action labels at the end
            if batch["input_ids"].size(1) > args.max_length:
                batch["input_ids"] = batch["input_ids"][:, -args.max_length:]
                batch["labels"] = batch["labels"][:, -args.max_length:]
                batch["attention_mask"] = batch["attention_mask"][:, -args.max_length:]

            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation
            loss.backward()

            total_loss += loss.item()

            if (step + 1) % args.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                pbar.set_postfix({"loss": f"{loss.item()*args.gradient_accumulation:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

                if is_main and global_step % args.log_interval == 0:
                    try:
                        wandb.log({
                            "train/loss": loss.item() * args.gradient_accumulation,
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/step": global_step,
                        })
                    except Exception:
                        pass

                if is_main and global_step % args.save_interval == 0 and global_step > 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(save_path)
                    tokenizer.save_pretrained(save_path)
                    print(f"  Saved checkpoint to {save_path}")

        # End of epoch - validation
        if is_main:
            model.eval()
            val_losses = []
            val_loader = DataLoader(
                val_ds, batch_size=1, shuffle=False,
                collate_fn=lambda b: collate_fn(b, pad_token_id),
            )
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validating", leave=False):
                    if batch["input_ids"].size(1) > args.max_length:
                        batch = {k: v[:, -args.max_length:].to(device) for k, v in batch.items()}
                    else:
                        batch = {k: v.to(device) for k, v in batch.items()}
                    out = model(**batch)
                    val_losses.append(out.loss.item())

            avg_val_loss = sum(val_losses) / len(val_losses)
            print(f"  Val loss: {avg_val_loss:.4f}")

            try:
                wandb.log({"val/loss": avg_val_loss, "val/epoch": epoch})
            except Exception:
                pass

            # Save best
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_path = os.path.join(args.output_dir, "best")
                model.save_pretrained(best_path)
                tokenizer.save_pretrained(best_path)
                print(f"  Best model saved (val_loss={best_val_loss:.4f})")

            model.train()

    # Save final
    if is_main:
        final_path = os.path.join(args.output_dir, "final")
        model.save_pretrained(final_path)
        tokenizer.save_pretrained(final_path)
        print(f"\nFinal model saved to {final_path}")
        try:
            wandb.finish()
        except Exception:
            pass

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
