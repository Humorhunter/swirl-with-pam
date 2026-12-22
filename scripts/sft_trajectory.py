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
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
REPO_ROOT = SRC_ROOT.parent
for _path in (REPO_ROOT, SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from data.split_guard import assert_not_test_split_path
from experiment_pipeline.common import json_safe
from experiment_pipeline.tracking import tracker_from_env
from utils import ensure_token_embeddings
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
    parser.add_argument("--data_path", type=str, required=True,
                        help="SFT root with train/val/hf_dataset, or a single HF dataset")
    parser.add_argument("--val_data_path", type=str, default=None,
                        help="Optional separate validation root. Defaults to data_path/val.")
    parser.add_argument("--output_dir", type=str, default="rlwm-checkpoints/Gemma_2B_Liquid-sft")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Max sequence length (pad/truncate)")
    parser.add_argument("--wandb_project", type=str, default="liquid-sft-trajectory")
    parser.add_argument("--tracking_project", type=str, default="swirl-sft-trajectory")
    parser.add_argument("--run_name", type=str, default=None)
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
    """Save final model in HuggingFace format. All ranks must call this."""
    hf_path = os.path.join(args.output_dir, "final")
    try:
        unwrapped = model_engine.module if model_engine is not None else model
        state_dict = unwrapped.state_dict()
        if is_main:
            os.makedirs(hf_path, exist_ok=True)
            torch.save(state_dict, os.path.join(hf_path, "pytorch_model.bin"))
            unwrapped.config.save_pretrained(hf_path)
            tokenizer.save_pretrained(hf_path)
            print(f"  Final model saved to {hf_path}", flush=True)
    except Exception as e:
        if is_main:
            print(f"  [WARN] Final save failed: {e}", flush=True)


def _resolve_split_dir(path: Path, split: str) -> Path | None:
    """Return a saved HF dataset directory for ``split`` if present."""
    candidates = [path / split / "hf_dataset", path / split]
    for candidate in candidates:
        if (candidate / "state.json").exists() or (candidate / "dataset_info.json").exists():
            return candidate
    return None


def load_train_val(data_path: str, val_data_path: str | None, seed: int, is_main: bool):
    """Load official train/val splits, falling back to a random split.

    The fallback is intentionally loud: random sliding-window splits leak
    overlapping windows and must not be used for paper numbers.
    """
    assert_not_test_split_path(data_path)
    if val_data_path:
        assert_not_test_split_path(val_data_path)
    root = Path(data_path)
    train_dir = _resolve_split_dir(root, "train")
    val_root = Path(val_data_path) if val_data_path else root
    val_dir = _resolve_split_dir(val_root, "val")

    if train_dir is not None:
        train_ds = load_from_disk(str(train_dir))
        if val_dir is not None:
            val_ds = load_from_disk(str(val_dir))
            if is_main:
                print(f"Using official train/val: {train_dir} / {val_dir}")
            return train_ds, val_ds
        if val_data_path:
            raise FileNotFoundError(
                f"Validation split not found under {val_root}; expected val/hf_dataset or val"
            )
        if is_main:
            print(
                "[WARN] Official train split found but no val split; "
                "proceeding without epoch validation."
            )
        return train_ds, None

    # Backward-compatible fallback for old single-dataset artifacts.
    dataset = load_from_disk(str(root))
    if is_main:
        print(
            "[WARN] No official train/val directories found; using a random "
            "90/10 split. This is NOT valid for paper evaluation."
        )
    split = dataset.train_test_split(test_size=0.1, seed=seed)
    return split["train"], split["test"]


class _NullTracker:
    def log(self, *args, **kwargs):
        return None

    def finish(self, *args, **kwargs):
        return None


def main():
    args = parse_args()

    # DeepSpeed handles distributed init, local_rank is set by launcher
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    global_rank = int(os.environ.get("RANK", 0))
    is_main = (global_rank == 0)
    tracker = (
        tracker_from_env(
            project=args.tracking_project,
            run_name=args.run_name or Path(args.output_dir).name,
            log_dir=Path(args.output_dir) / "tracking",
            job_type="train",
            tags=["sft", "trajectory"],
            config=json_safe(vars(args)),
        )
        if is_main
        else _NullTracker()
    )
    try:
        _run(args, tracker, local_rank, world_size, global_rank, is_main)
    except Exception as exc:
        if is_main:
            tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise


def _run(args, tracker, local_rank, world_size, global_rank, is_main):
    torch.cuda.set_device(local_rank)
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
    ensure_token_embeddings(model, tokenizer)
    model.gradient_checkpointing_enable()
    model = model.to(device)

    if is_main:
        params_b = sum(p.numel() for p in model.parameters()) / 1e9
        print(f"Model params: {params_b:.2f}B")

    # Dataset
    if is_main:
        print(f"Loading dataset from {args.data_path}")
    train_ds, val_ds = load_train_val(
        args.data_path, args.val_data_path, seed=args.seed, is_main=is_main
    )
    if args.debug:
        train_ds = train_ds.select(range(min(100, len(train_ds))))
        if val_ds is not None:
            val_ds = val_ds.select(range(min(20, len(val_ds))))

    if world_size > 1:
        train_ds = train_ds.shard(num_shards=world_size, index=global_rank)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id),
        num_workers=0,
        pin_memory=False,
    )

    if is_main:
        val_size = len(val_ds) if val_ds is not None else 0
        print(f"Train samples: {len(train_ds)}, Val samples: {val_size}")
        print(f"Batch size: {args.batch_size}, Grad accum: {args.gradient_accumulation}")
        print(f"Effective batch: {args.batch_size * args.gradient_accumulation * world_size}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    # DeepSpeed engine
    total_steps = math.ceil(len(train_loader) / args.gradient_accumulation) * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    try:
        if args.deepspeed_config:
            if is_main:
                print(f"Initializing DeepSpeed with {args.deepspeed_config}")
            try:
                import deepspeed
            except ImportError as exc:
                raise RuntimeError(
                    "--deepspeed_config requires the deepspeed package"
                ) from exc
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
    except Exception as exc:
        tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise

    wandb_module = None
    if is_main:
        try:
            import wandb as wandb_module
            wandb_module.init(project=args.wandb_project, name=os.path.basename(args.output_dir))
        except Exception:
            wandb_module = None

    os.makedirs(args.output_dir, exist_ok=True)

    try:
        # Training loop
        global_step = 0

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
                    if is_main:
                        if model_engine is not None:
                            current_lr = model_engine.get_lr()[0] if hasattr(model_engine, 'get_lr') else args.lr
                        else:
                            current_lr = scheduler.get_last_lr()[0]
                        pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{current_lr:.2e}"})

                        train_metrics = {
                            "train/loss": loss.item(),
                            "train/lr": current_lr,
                            "train/epoch": epoch + micro_step / max(1, len(train_loader)),
                            "train/global_step": global_step,
                        }
                        tracker.log(train_metrics, step=global_step)
                        if global_step % args.log_interval == 0 and wandb_module is not None:
                            try:
                                wandb_module.log(train_metrics)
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

            # End of epoch — validation (main only), then save (all ranks)
            if is_main and val_ds is not None:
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
                        if model_engine is not None:
                            out = model_engine.module(**batch)
                        else:
                            out = model(**batch)
                        val_losses.append(out.loss.item())

                avg_val_loss = sum(val_losses) / len(val_losses)
                print(f"  Val loss: {avg_val_loss:.4f}")
                tracker.log(
                    {
                        "val/loss": avg_val_loss,
                        "val/epoch": epoch,
                        "val/global_step": global_step,
                    },
                    step=global_step,
                )
                if wandb_module is not None:
                    try:
                        wandb_module.log({"val/loss": avg_val_loss, "val/epoch": epoch})
                    except Exception:
                        pass

            # Epoch-end HuggingFace save (all ranks must participate in NCCL all_gather)
            save_model_final(args, model_engine, model, tokenizer, is_main)
            model.train()

        # Save final (all ranks participate)
        save_model_final(args, model_engine, model, tokenizer, is_main)
        if is_main:
            print(f"\nTraining complete. Final model saved.")
            if wandb_module is not None:
                try:
                    wandb_module.finish()
                except Exception:
                    pass
            tracker.finish("success")
    except Exception as exc:
        tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
