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
import shutil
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
from torch.utils.data import DataLoader, Sampler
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
    parser.add_argument("--contrastive_weight", type=float, default=0.0,
                        help="Deprecated alias kept for explicit default; 0 disables paired contrastive FDM SFT")
    parser.add_argument("--contrastive_margin", type=float, default=0.03,
                        help="Hinge margin in mean-token CE for paired corrupted plans")
    parser.add_argument("--ordinal_weight", type=float, default=0.0,
                        help="Weight for nested perturb_1 > perturb_2 hinge on triplet plan rows")
    parser.add_argument("--ordinal_margin", type=float, default=0.03,
                        help="Hinge margin in mean-token CE for nested plan ordering")
    parser.add_argument("--perturb1_ce_weight", type=float, default=0.0,
                        help="Positive target-CE anchor weight on triplet perturb_1 rows")
    parser.add_argument("--perturb2_ce_weight", type=float, default=0.0,
                        help="Positive target-CE anchor weight on triplet perturb_2 rows")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=8192,
                        help="Locked max sequence length; longer batches fail loudly")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Optional common optimizer-step budget across roles")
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

    result = {
        "input_ids": padded_ids,
        "labels": padded_labels,
        "attention_mask": attention_mask,
    }
    if batch and "is_negative" in batch[0]:
        result["is_negative"] = torch.tensor(
            [int(x["is_negative"]) for x in batch], dtype=torch.long
        )
    if batch and "group_role" in batch[0]:
        result["group_role"] = torch.tensor(
            [int(x["group_role"]) for x in batch], dtype=torch.long
        )
    return result


class GroupSequenceSampler(Sampler[int]):
    """Sample ordered contrastive groups as adjacent micro-batches."""

    def __init__(self, num_rows: int, *, group_size: int = 2, seed: int = 42):
        self.group_size = int(group_size)
        if self.group_size <= 0:
            raise ValueError("group_size must be positive")
        if int(num_rows) % self.group_size != 0:
            raise ValueError(
                f"contrastive dataset rows must divide evenly into groups of {self.group_size}"
            )
        self.num_rows = int(num_rows)
        self.num_groups = self.num_rows // self.group_size
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1
        order = torch.randperm(self.num_groups, generator=generator).tolist()
        for group_id in order:
            start = group_id * self.group_size
            for offset in range(self.group_size):
                yield start + offset

    def __len__(self) -> int:
        return self.num_rows


class PairSequenceSampler(GroupSequenceSampler):
    """Sample paired rows as adjacent micro-batches in a shuffled pair order."""

    def __init__(self, num_rows: int, *, seed: int = 42):
        super().__init__(num_rows, group_size=2, seed=seed)
        self.num_pairs = self.num_groups


def validate_contrastive_dataset(dataset, *, world_size: int = 1) -> None:
    if "group_role" in dataset.column_names:
        if len(dataset) % (3 * max(1, int(world_size))) != 0:
            raise ValueError(
                "contrastive triplet rows must divide evenly into adjacent triplets per rank"
            )
        roles = [int(x) for x in dataset["group_role"]]
        if any(
            roles[index] != 0 or roles[index + 1] != 1 or roles[index + 2] != 2
            for index in range(0, len(roles), 3)
        ):
            raise ValueError(
                "triplet dataset rows must be ordered [true, perturb_1, perturb_2] triplets"
            )
        return
    if "is_negative" not in dataset.column_names:
        raise ValueError("contrastive data must contain an is_negative column")
    if len(dataset) % (2 * max(1, int(world_size))) != 0:
        raise ValueError(
            "contrastive data rows must divide evenly into adjacent pairs per rank"
        )
    flags = [int(x) for x in dataset["is_negative"]]
    if any(flags[index] != 0 or flags[index + 1] != 1 for index in range(0, len(flags), 2)):
        raise ValueError("contrastive dataset rows must be ordered [positive, negative] pairs")


def compute_triplet_row_loss(
    token_ce,
    *,
    group_role: int,
    pending_true_ce,
    pending_perturb1_ce,
    contrastive_weight: float,
    ordinal_weight: float,
    contrastive_margin: float,
    ordinal_margin: float,
    perturb1_ce_weight: float = 0.0,
    perturb2_ce_weight: float = 0.0,
):
    """Return (training loss, logged loss, next true CE, next perturb_1 CE).

    Perturbation rows retain a positive target-CE anchor so they cannot drift to
    unboundedly bad/overconfident predictions once the one-sided hinge turns off.
    """
    ce_value = float(token_ce.detach().item())
    if group_role == 0:
        if pending_true_ce is not None or pending_perturb1_ce is not None:
            raise RuntimeError("triplet true row without optimizer boundary")
        return token_ce, None, ce_value, None
    if group_role == 1:
        if pending_true_ce is None or pending_perturb1_ce is not None:
            raise RuntimeError("triplet perturb_1 row out of order")
        margin_true = token_ce.new_tensor(float(contrastive_margin))
        hinge_true = torch.relu(margin_true - (token_ce - pending_true_ce))
        loss = (
            float(perturb1_ce_weight) * token_ce
            + float(contrastive_weight) * hinge_true
        )
        log_loss = (
            pending_true_ce
            + float(perturb1_ce_weight) * ce_value
            + float(contrastive_weight) * float(hinge_true.detach().item())
        )
        return loss, log_loss, pending_true_ce, ce_value
    if group_role == 2:
        if pending_true_ce is None or pending_perturb1_ce is None:
            raise RuntimeError("triplet perturb_2 row out of order")
        margin_true = token_ce.new_tensor(float(contrastive_margin))
        margin_ordinal = token_ce.new_tensor(float(ordinal_margin))
        hinge_true = torch.relu(margin_true - (token_ce - pending_true_ce))
        hinge_nested = torch.relu(
            margin_ordinal - (token_ce - pending_perturb1_ce)
        )
        loss = (
            float(perturb2_ce_weight) * token_ce
            + float(contrastive_weight) * hinge_true
            + float(ordinal_weight) * hinge_nested
        )
        log_loss = (
            pending_true_ce
            + float(perturb2_ce_weight) * ce_value
            + float(contrastive_weight) * float(hinge_true.detach().item())
            + float(ordinal_weight) * float(hinge_nested.detach().item())
        )
        return loss, log_loss, None, None
    raise ValueError(f"invalid group_role {group_role}")


def accumulation_schedule(
    num_micro_batches: int,
    gradient_accumulation: int,
    *,
    drop_partial: bool = False,
) -> dict:
    accum = max(1, int(gradient_accumulation))
    micro = max(0, int(num_micro_batches))
    full_steps = micro // accum
    remainder = micro % accum
    if drop_partial:
        return {
            "optimizer_steps": full_steps,
            "flushed_partial": 0,
            "micro_limit": full_steps * accum,
            "final_partial_micro_batches": remainder,
        }
    return {
        "optimizer_steps": full_steps + (1 if remainder else 0),
        "flushed_partial": remainder,
        "micro_limit": micro,
        "final_partial_micro_batches": remainder,
    }


def validate_batch_length(batch: dict, max_length: int) -> int:
    width = int(batch["input_ids"].size(1))
    if width > int(max_length):
        raise ValueError(
            f"sequence length {width} exceeds locked max_length {max_length}; "
            "refusing silent truncation for paper training"
        )
    return width


def cleanup_checkpoint_dirs(output_dir: str) -> list[str]:
    removed = []
    root = Path(output_dir)
    if not root.exists():
        return removed
    for path in root.glob("checkpoint-*"):
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(str(path))
    return removed


def _save_hf_model(args, model_engine, model, tokenizer, is_main, subdir):
    hf_path = os.path.join(args.output_dir, subdir)
    try:
        if model_engine is not None:
            saved = model_engine.save_16bit_model(
                hf_path, save_filename="pytorch_model.bin"
            )
            if is_main:
                if not saved:
                    raise RuntimeError(
                        "DeepSpeed did not save consolidated 16-bit weights"
                    )
                unwrapped = model_engine.module
                os.makedirs(hf_path, exist_ok=True)
                unwrapped.config.save_pretrained(hf_path)
                tokenizer.save_pretrained(hf_path)
                print(f"  Model saved to {hf_path}", flush=True)
        elif is_main:
            state_dict = model.state_dict()
            os.makedirs(hf_path, exist_ok=True)
            torch.save(state_dict, os.path.join(hf_path, "pytorch_model.bin"))
            model.config.save_pretrained(hf_path)
            tokenizer.save_pretrained(hf_path)
            print(f"  Model saved to {hf_path}", flush=True)
    except Exception as e:
        if is_main:
            print(f"  [WARN] Save failed: {e}", flush=True)
        raise


def save_model_best(args, model_engine, model, tokenizer, is_main):
    """Save best model in HuggingFace format. All ranks must call this."""
    _save_hf_model(args, model_engine, model, tokenizer, is_main, "best")


def save_model_final(args, model_engine, model, tokenizer, is_main):
    """Save final model in HuggingFace format. All ranks must call this."""
    _save_hf_model(args, model_engine, model, tokenizer, is_main, "final")


def distributed_barrier():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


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
    if root.name == "hf_dataset" and root.parent.name == "train":
        root = root.parent.parent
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

    triplet_mode = "group_role" in train_ds.column_names
    contrastive = (
        float(args.contrastive_weight) > 0.0 or float(args.ordinal_weight) > 0.0
    )
    if triplet_mode and not contrastive:
        raise ValueError(
            "triplet dataset requires a positive contrastive_weight or ordinal_weight"
        )
    if contrastive:
        if args.batch_size != 1:
            raise ValueError("contrastive training requires batch_size=1")
        if triplet_mode:
            if int(args.gradient_accumulation) != 3:
                raise ValueError(
                    "triplet contrastive training requires gradient_accumulation=3"
                )
            if float(args.ordinal_weight) <= 0.0:
                raise ValueError("triplet training requires ordinal_weight > 0")
            if float(args.ordinal_margin) < 0.0:
                raise ValueError("ordinal_margin must be non-negative")
            if float(args.perturb1_ce_weight) <= 0.0 or float(args.perturb2_ce_weight) <= 0.0:
                raise ValueError(
                    "triplet training requires positive perturb1_ce_weight and "
                    "perturb2_ce_weight anchors"
                )
        else:
            if float(args.ordinal_weight) > 0.0:
                raise ValueError(
                    "--ordinal_weight requires a triplet dataset with group_role"
                )
            if int(args.gradient_accumulation) != 2:
                raise ValueError("contrastive training requires gradient_accumulation=2")
        if float(args.contrastive_margin) < 0.0:
            raise ValueError("contrastive_margin must be non-negative")
        validate_contrastive_dataset(train_ds, world_size=world_size)
        if val_ds is not None:
            raise ValueError(
                "contrastive recovery runs must not run validation-based selection; "
                "supply a train-only pair dataset"
            )
    if world_size > 1:
        train_ds = train_ds.shard(
            num_shards=world_size,
            index=global_rank,
            contiguous=bool(contrastive),
        )
    if contrastive:
        validate_contrastive_dataset(train_ds, world_size=1)
        group_size = 3 if triplet_mode else 2
        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=False,
            sampler=GroupSequenceSampler(
                len(train_ds), group_size=group_size, seed=args.seed
            ),
            collate_fn=lambda b: collate_fn(b, pad_token_id),
            num_workers=0,
            pin_memory=False,
        )
    else:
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
    grad_accum = max(1, int(args.gradient_accumulation))
    ds_planned = bool(args.deepspeed_config)
    epoch_plan = accumulation_schedule(
        len(train_loader), grad_accum, drop_partial=ds_planned
    )
    if epoch_plan["optimizer_steps"] <= 0:
        raise ValueError(
            "not enough training micro-batches for one optimizer step at "
            f"gradient_accumulation={grad_accum}"
        )
    nominal_steps = epoch_plan["optimizer_steps"] * args.num_epochs
    if args.max_steps is not None:
        total_steps = min(nominal_steps, max(1, int(args.max_steps)))
    else:
        total_steps = nominal_steps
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
            ds_config["train_batch_size"] = args.batch_size * grad_accum * world_size
            ds_config["gradient_clipping"] = args.max_grad_norm
            ds_config["zero_optimization"] = dict(
                ds_config.get("zero_optimization") or {}
            )
            ds_config["zero_optimization"].setdefault("stage", 2)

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
        last_loss = None
        max_steps_reached = False

        def log_step(loss_value, micro_step, loader_len, epoch):
            nonlocal global_step
            global_step += 1
            if is_main:
                if model_engine is not None and hasattr(model_engine, "get_lr"):
                    current_lr = model_engine.get_lr()[0]
                else:
                    current_lr = scheduler.get_last_lr()[0]
                train_metrics = {
                    "train/loss": float(loss_value),
                    "train/lr": current_lr,
                    "train/epoch": epoch + micro_step / max(1, loader_len),
                    "train/global_step": global_step,
                }
                tracker.log(train_metrics, step=global_step)
                if global_step % args.log_interval == 0 and wandb_module is not None:
                    try:
                        wandb_module.log(train_metrics)
                    except Exception:
                        pass
            return current_lr if is_main else None

        for epoch in range(args.num_epochs):
            if max_steps_reached or global_step >= total_steps:
                break
            if is_main:
                print(f"\n=== Epoch {epoch+1}/{args.num_epochs} ===")

            model.train()
            micro_step = 0
            pending_micro = 0
            pending_true_ce = None
            pending_perturb1_ce = None
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not is_main)
            for batch_index, batch in enumerate(pbar):
                if ds_planned and batch_index >= epoch_plan["micro_limit"]:
                    break
                if global_step >= total_steps:
                    max_steps_reached = True
                    break
                micro_step += 1
                batch = {k: v.to(device) for k, v in batch.items()}
                validate_batch_length(batch, args.max_length)
                is_negative_batch = batch.pop("is_negative", None)
                group_role_batch = batch.pop("group_role", None)
                if contrastive:
                    if triplet_mode:
                        if group_role_batch is None:
                            raise ValueError("triplet contrastive batch is missing group_role")
                        group_role = int(group_role_batch.item())
                        if group_role == 0:
                            if pending_true_ce is not None or pending_perturb1_ce is not None:
                                raise RuntimeError("triplet true row without optimizer boundary")
                        elif group_role == 1:
                            if pending_true_ce is None or pending_perturb1_ce is not None:
                                raise RuntimeError("triplet perturb_1 row out of order")
                        elif group_role == 2:
                            if pending_true_ce is None or pending_perturb1_ce is None:
                                raise RuntimeError("triplet perturb_2 row out of order")
                        else:
                            raise ValueError(f"invalid group_role {group_role}")
                    else:
                        if is_negative_batch is None:
                            raise ValueError("contrastive batch is missing is_negative")
                        is_negative = bool(int(is_negative_batch.item()))
                        if is_negative and pending_true_ce is None:
                            raise RuntimeError("negative contrastive row without preceding positive")
                        if not is_negative and pending_true_ce is not None:
                            raise RuntimeError("positive contrastive row without optimizer boundary")

                active_model = model_engine if model_engine is not None else model
                outputs = active_model(**batch)
                token_ce = outputs.loss
                log_loss = None
                if contrastive:
                    if triplet_mode:
                        loss, log_loss, pending_true_ce, pending_perturb1_ce = (
                            compute_triplet_row_loss(
                                token_ce,
                                group_role=group_role,
                                pending_true_ce=pending_true_ce,
                                pending_perturb1_ce=pending_perturb1_ce,
                                contrastive_weight=float(args.contrastive_weight),
                                ordinal_weight=float(args.ordinal_weight),
                                contrastive_margin=float(args.contrastive_margin),
                                ordinal_margin=float(args.ordinal_margin),
                                perturb1_ce_weight=float(args.perturb1_ce_weight),
                                perturb2_ce_weight=float(args.perturb2_ce_weight),
                            )
                        )
                    elif not is_negative:
                        pending_true_ce = float(token_ce.detach().item())
                        loss = token_ce
                    else:
                        delta = token_ce - pending_true_ce
                        margin_tensor = token_ce.new_tensor(float(args.contrastive_margin))
                        hinge = torch.relu(margin_tensor - delta)
                        loss = float(args.contrastive_weight) * hinge
                        hinge_value = float(hinge.detach().item())
                        log_loss = pending_true_ce + float(args.contrastive_weight) * hinge_value
                        pending_true_ce = None
                else:
                    loss = token_ce
                last_loss = loss

                if model_engine is not None:
                    is_boundary = bool(
                        model_engine.is_gradient_accumulation_boundary()
                    )
                    model_engine.backward(loss)
                    model_engine.step()
                else:
                    (loss / grad_accum).backward()
                    pending_micro += 1
                    is_boundary = pending_micro % grad_accum == 0
                    if is_boundary:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), args.max_grad_norm
                        )
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        pending_micro = 0

                if is_boundary:
                    if contrastive:
                        if triplet_mode:
                            if pending_true_ce is not None or pending_perturb1_ce is not None:
                                raise RuntimeError(
                                    "optimizer boundary occurred mid contrastive triplet"
                                )
                        elif pending_true_ce is not None:
                            raise RuntimeError("optimizer boundary occurred mid contrastive pair")
                    reported_loss = log_loss if log_loss is not None else loss.item()
                    log_step(
                        reported_loss, micro_step, len(train_loader), epoch
                    )
                    pbar.set_postfix(
                        {"loss": f"{reported_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"}
                    )
                    if global_step >= total_steps:
                        max_steps_reached = True
                        break

            if (
                model_engine is None
                and pending_micro > 0
                and global_step < total_steps
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                pending_micro = 0
                log_step(
                    last_loss.item() if last_loss is not None else 0.0,
                    micro_step,
                    len(train_loader),
                    epoch,
                )

            if val_ds is not None and global_step > 0:
                distributed_barrier()
                model.eval()
                val_shard = val_ds
                if world_size > 1:
                    val_shard = val_ds.shard(
                        num_shards=world_size, index=global_rank
                    )
                val_loader = DataLoader(
                    val_shard,
                    batch_size=1,
                    shuffle=False,
                    collate_fn=lambda b: collate_fn(b, pad_token_id),
                )
                local_val_loss = 0.0
                local_val_count = 0
                with torch.no_grad():
                    for batch in tqdm(
                        val_loader, desc="Validating", leave=False, disable=not is_main
                    ):
                        batch = {k: v.to(device) for k, v in batch.items()}
                        validate_batch_length(batch, args.max_length)
                        if model_engine is not None:
                            out = model_engine.module(**batch)
                        else:
                            out = model(**batch)
                        local_val_loss += float(out.loss.item())
                        local_val_count += 1

                total_val_loss = local_val_loss
                total_val_count = local_val_count
                if (
                    world_size > 1
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    stats = torch.tensor(
                        [local_val_loss, local_val_count],
                        dtype=torch.float64,
                        device=device,
                    )
                    torch.distributed.all_reduce(stats)
                    total_val_loss = float(stats[0].item())
                    total_val_count = int(stats[1].item())
                if is_main and total_val_count > 0:
                    avg_val_loss = total_val_loss / total_val_count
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
                            wandb_module.log(
                                {"val/loss": avg_val_loss, "val/epoch": epoch}
                            )
                        except Exception:
                            pass
                model.train()
                distributed_barrier()

        if global_step < total_steps:
            raise RuntimeError(
                f"training ended early at step {global_step}/{total_steps}"
            )
        distributed_barrier()
        save_model_final(args, model_engine, model, tokenizer, is_main)
        distributed_barrier()
        removed = cleanup_checkpoint_dirs(args.output_dir) if is_main else []
        if is_main:
            print("Training complete. Final model saved.")
            if removed:
                print(f"Removed trainer checkpoints: {len(removed)}")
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
