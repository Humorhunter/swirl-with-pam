#!/usr/bin/env python3
"""Standalone PAM GRPO training with frozen FDM/IDP rewards and separate KL ref."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

_original_torch_save = torch.save


def _safe_torch_save(obj, f, *args, **kwargs):
    kwargs["_use_new_zipfile_serialization"] = False
    return _original_torch_save(obj, f, *args, **kwargs)


torch.save = _safe_torch_save

from datasets import concatenate_datasets, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser
from trl import GRPOConfig, ModelConfig

SRC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_ROOT.parent
for path in (SRC_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data.split_guard import assert_not_test_split_path
from experiment_pipeline.common import json_safe
from experiment_pipeline.tracking import make_trainer_callback, tracker_from_env
from grpo.fdm_reward import FDMActionRewardModule
from grpo.ref_model import RefModelProvider
from grpo.reward_module import IDPRewardModule
from grpo_idp.grpo_trainer import LiquidGRPOTrainer
from utils import ensure_token_embeddings


@dataclass
class PAMGRPOConfig(GRPOConfig):
    dataset_paths: List[str] = field(default_factory=list)
    eval_dataset_path: Optional[str] = field(default=None)
    reward_model_path: Optional[str] = field(default=None)
    idp_reward_model_path: Optional[str] = field(default=None)
    ref_model_path: Optional[str] = field(default=None)
    allow_self_reward: bool = field(default=False)
    fdm_reward_weight: float = field(default=1.0)
    idp_reward_weight: float = field(default=0.0)
    chunk_size: int = field(default=4)
    max_completion_length: int = field(default=128)
    our_temperature: float = field(default=0.8)
    our_top_p: float = field(default=0.9)
    our_top_k: Optional[int] = field(default=None)
    frame_token_length: int = field(default=1024)


class IDPFromFutureActions:
    __name__ = "idp_reward"

    def __init__(self, module: IDPRewardModule):
        self.module = module

    def to_device(self):
        self.module.to_device()

    def to_cpu(self):
        self.module.to_cpu()

    def __call__(
        self,
        prompts: List[torch.Tensor],
        completions: List[torch.Tensor],
        future_action_ids: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        if future_action_ids is None:
            raise KeyError(
                "IDPFromFutureActions requires future_action_ids from PAM samples"
            )
        return self.module(
            prompts=prompts,
            completions=completions,
            action_input_ids=future_action_ids,
        )


def collate_pam(examples: List[Dict[str, Any]], tokenizer) -> Dict[str, Any]:
    batch = {
        "input_ids": [],
        "attention_mask": [],
        "reward_prompt_ids": [],
        "reward_prompt_mask": [],
        "source_image_ids": [],
        "target_image_ids": [],
        "frame_image_ids": [],
        "future_image_ids": [],
        "future_action_ids": [],
        "num_past_frames": [],
        "num_future_frames": [],
        "past_actions": [],
        "future_action_segments": [],
    }
    for example in examples:
        prompt = torch.tensor(example["pam_prompt_ids"], dtype=torch.long)
        reward_prompt = torch.tensor(example["reward_prompt_ids"], dtype=torch.long)
        batch["input_ids"].append(prompt)
        batch["attention_mask"].append(torch.ones(len(prompt), dtype=torch.long))
        batch["reward_prompt_ids"].append(reward_prompt)
        batch["reward_prompt_mask"].append(
            torch.ones(len(reward_prompt), dtype=torch.long)
        )
        batch["source_image_ids"].append(
            torch.tensor(example["source_image_ids"], dtype=torch.long)
        )
        batch["target_image_ids"].append(
            torch.tensor(example["target_image_ids"], dtype=torch.long)
        )
        batch["frame_image_ids"].append(
            torch.tensor(example["frame_image_ids"], dtype=torch.long)
        )
        batch["future_image_ids"].append(
            torch.tensor(example["future_image_ids"], dtype=torch.long)
        )
        batch["future_action_ids"].append(
            torch.tensor(example["future_action_ids"], dtype=torch.long)
        )
        batch["num_past_frames"].append(int(example["num_past_frames"]))
        batch["num_future_frames"].append(int(example["num_future_frames"]))
        batch["past_actions"].append([str(x) for x in example["past_actions"]])
        batch["future_action_segments"].append(
            [
                torch.tensor(segment, dtype=torch.long)
                for segment in example.get("future_action_segments", [])
            ]
        )
    max_prompt_len = max(int(item.shape[0]) for item in batch["input_ids"])
    padded_ids, padded_mask = [], []
    for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
        pad_len = max_prompt_len - ids.shape[0]
        if pad_len > 0:
            padded_ids.append(
                torch.nn.functional.pad(
                    ids, (pad_len, 0), value=tokenizer.pad_token_id
                )
            )
            padded_mask.append(
                torch.nn.functional.pad(mask, (pad_len, 0), value=0)
            )
        else:
            padded_ids.append(ids)
            padded_mask.append(mask)
    max_reward_len = max(int(item.shape[0]) for item in batch["reward_prompt_ids"])
    reward_ids, reward_mask = [], []
    for ids, mask in zip(batch["reward_prompt_ids"], batch["reward_prompt_mask"]):
        pad_len = max_reward_len - ids.shape[0]
        if pad_len > 0:
            reward_ids.append(
                torch.nn.functional.pad(
                    ids, (pad_len, 0), value=tokenizer.pad_token_id
                )
            )
            reward_mask.append(
                torch.nn.functional.pad(mask, (pad_len, 0), value=0)
            )
        else:
            reward_ids.append(ids)
            reward_mask.append(mask)
    return {
        "input_ids": torch.stack(padded_ids),
        "attention_mask": torch.stack(padded_mask),
        "reward_prompt_ids": torch.stack(reward_ids),
        "reward_prompt_mask": torch.stack(reward_mask),
        "source_image_ids": batch["source_image_ids"],
        "target_image_ids": batch["target_image_ids"],
        "frame_image_ids": batch["frame_image_ids"],
        "future_image_ids": batch["future_image_ids"],
        "future_action_ids": batch["future_action_ids"],
        "num_past_frames": batch["num_past_frames"],
        "num_future_frames": batch["num_future_frames"],
        "past_actions": batch["past_actions"],
        "future_action_segments": batch["future_action_segments"],
    }


def validate_pam_checkpoint_roles(
    *,
    policy_path: str,
    reward_path: str,
    ref_path: str,
    allow_self_reward: bool = False,
) -> None:
    policy_real = os.path.realpath(os.path.abspath(policy_path))
    reward_real = os.path.realpath(os.path.abspath(reward_path))
    ref_real = os.path.realpath(os.path.abspath(ref_path))
    if not allow_self_reward and reward_real == policy_real:
        raise ValueError(
            "PAM reward model must be a frozen checkpoint distinct from policy; "
            "pass allow_self_reward=True only for legacy diagnostics"
        )
    if reward_real == ref_real:
        raise ValueError(
            "PAM reward model and KL reference must be separate checkpoints"
        )


def load_pam_datasets(config, tokenizer):
    loaded = []
    for path in config.dataset_paths:
        assert_not_test_split_path(path)
        loaded.append(load_from_disk(path))
    if not loaded:
        raise RuntimeError(f"No train datasets loaded from {config.dataset_paths}")
    train_dataset = concatenate_datasets(loaded).shuffle(seed=42)
    eval_dataset = None
    if config.eval_dataset_path:
        assert_not_test_split_path(config.eval_dataset_path)
        eval_dataset = load_from_disk(config.eval_dataset_path)
    return train_dataset, eval_dataset


def main() -> None:
    parser = HfArgumentParser((PAMGRPOConfig, ModelConfig))
    config, model_config = parser.parse_args_into_dataclasses()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset, eval_dataset = load_pam_datasets(config, tokenizer)
    if world_size > 1:
        full_size = len(train_dataset)
        min_shard_size = full_size // world_size
        train_dataset = train_dataset.shard(
            num_shards=world_size, index=global_rank
        ).select(range(min_shard_size))
    if global_rank == 0:
        print(f"Total Global Train Samples: {len(train_dataset)}")

    reward_path, ref_path = resolve_pam_checkpoints(
        model_config.model_name_or_path,
        config.reward_model_path,
        config.ref_model_path,
        config.allow_self_reward,
    )
    validate_pam_checkpoint_roles(
        policy_path=model_config.model_name_or_path,
        reward_path=reward_path,
        ref_path=ref_path,
        allow_self_reward=config.allow_self_reward,
    )

    device = torch.device(f"cuda:{local_rank}")
    torch_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    reward_funcs = []
    reward_weights = []
    if config.fdm_reward_weight != 0:
        reward_funcs.append(
            FDMActionRewardModule(
                model_path=reward_path,
                tokenizer=tokenizer,
                device=device,
                torch_dtype=torch_dtype,
                frame_token_length=config.frame_token_length,
            )
        )
        reward_weights.append(float(config.fdm_reward_weight))
    if config.idp_reward_model_path and config.idp_reward_weight != 0:
        reward_funcs.append(
            IDPFromFutureActions(
                IDPRewardModule(
                    model_path=config.idp_reward_model_path,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch_dtype,
                    frame_token_length=config.frame_token_length,
                )
            )
        )
        reward_weights.append(float(config.idp_reward_weight))
    if not reward_funcs:
        raise ValueError("PAM GRPO requires at least one nonzero reward weight")

    ref_provider = RefModelProvider(
        model_path=ref_path,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=torch_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name_or_path,
        torch_dtype=torch_dtype,
        attn_implementation="flash_attention_2",
        use_cache=False,
        low_cpu_mem_usage=True,
    )
    ensure_token_embeddings(model, tokenizer)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    log_dir = Path(config.output_dir) / "tracking"
    tracker = tracker_from_env(
        project="swirl-pam-grpo",
        run_name=config.run_name or Path(config.output_dir).name,
        log_dir=log_dir,
        job_type="train",
        tags=["grpo", "pam"],
        config=json_safe(
            {
                "grpo": asdict(config),
                "model": asdict(model_config),
                "reward_path": reward_path,
                "ref_path": ref_path,
                "idp_reward_model_path": config.idp_reward_model_path,
                "fdm_reward_weight": config.fdm_reward_weight,
                "idp_reward_weight": config.idp_reward_weight,
            }
        ),
    )
    try:
        trainer = LiquidGRPOTrainer(
            model=model,
            args=config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            reward_weights=reward_weights,
            ref_model_provider=ref_provider,
            data_collator=lambda batch: collate_pam(batch, tokenizer),
            callbacks=[make_trainer_callback(tracker)],
        )
        print("Starting PAM GRPO Training...")
        trainer.train()
        if global_rank == 0:
            trainer.save_model(config.output_dir)
            tokenizer.save_pretrained(config.output_dir)
        tracker.finish("success")
    except Exception as exc:
        tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise


def resolve_pam_checkpoints(
    policy_path: str,
    reward_model_path: Optional[str],
    ref_model_path: Optional[str],
    allow_self_reward: bool = False,
):
    from grpo.checkpoints import resolve_standalone_checkpoints

    if not reward_model_path:
        raise ValueError(
            "PAM GRPO requires --reward_model_path for the frozen FDM action reward"
        )
    return resolve_standalone_checkpoints(
        policy_path,
        reward_model_path,
        ref_model_path,
        allow_self_reward=allow_self_reward,
    )


if __name__ == "__main__":
    main()
