import os
import sys
from pathlib import Path
import torch

_original_torch_save = torch.save
def safe_torch_save(obj, f, *args, **kwargs):
    kwargs["_use_new_zipfile_serialization"] = False
    return _original_torch_save(obj, f, *args, **kwargs)
torch.save = safe_torch_save

if int(os.environ.get("RANK", 0)) != 0:
    os.environ["WANDB_MODE"] = "disabled"

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser
from datasets import load_from_disk, concatenate_datasets
from trl import GRPOConfig, ModelConfig

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from grpo_trainer import LiquidGRPOTrainer
from grpo.ref_model import RefModelProvider
from data.split_guard import assert_not_test_split_path
from reward_module import FDPRewardModule
from grpo.checkpoints import resolve_standalone_checkpoints
from utils import ensure_token_embeddings
from experiment_pipeline.common import json_safe
from experiment_pipeline.tracking import make_trainer_callback, tracker_from_env

@dataclass
class LiquidGRPOConfig(GRPOConfig):
    dataset_paths: List[str] = field(default_factory=list)
    eval_dataset_path: Optional[str] = field(default=None, metadata={"help": "Path to tokenized validation dataset"})
    reward_model_path: Optional[str] = field(default=None, metadata={"help": "Frozen reward checkpoint"})
    ref_model_path: Optional[str] = field(default=None, metadata={"help": "KL reference checkpoint"})
    allow_self_reward: bool = field(default=False, metadata={"help": "Explicitly allow reward path == policy path"})
    chunk_size: int = field(default=4)
    max_completion_length: int = field(default=128, metadata={"help": "Max text tokens for IDP"})
    our_temperature: float = field(default=0.8, metadata={"help": "GRPO decoding temperature for IDP"})
    our_top_p: float = field(default=0.9, metadata={"help": "GRPO decoding top_p for IDP"})
    our_top_k: int = field(default=None, metadata={"help": "GRPO decoding top_k for IDP"})

def main():
    parser = HfArgumentParser((LiquidGRPOConfig, ModelConfig))
    config, model_config = parser.parse_args_into_dataclasses()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))

    print(f"[Init] Global Rank: {global_rank}, World Size: {world_size}")

    tokenizer = AutoTokenizer.from_pretrained(model_config.model_name_or_path, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading Datasets from {config.dataset_paths}...")
    loaded_datasets = []
    for path in config.dataset_paths:
        assert_not_test_split_path(path)
        try:
            d = load_from_disk(path)
            loaded_datasets.append(d)
        except Exception as e:
            print(f"[Error] Failed to load {path}: {e}")

    if not loaded_datasets:
        raise RuntimeError(f"No train datasets could be loaded from {config.dataset_paths}")
    full_dataset = concatenate_datasets(loaded_datasets)
    full_dataset = full_dataset.shuffle(seed=42)

    eval_dataset = None
    if config.eval_dataset_path:
        try:
            eval_dataset = load_from_disk(config.eval_dataset_path)
            if global_rank == 0:
                print(f"Loaded eval dataset: {len(eval_dataset)} samples")
        except Exception as e:
            print(f"[Error] Failed to load eval dataset {config.eval_dataset_path}: {e}")

    if global_rank == 0:
        print(f"Total Global Samples: {len(full_dataset)}")

    if world_size > 1:
        full_dataset = full_dataset.shard(num_shards=world_size, index=global_rank)
        print(f"[Rank {global_rank}] Sharded dataset. My samples: {len(full_dataset)}")
    else:
        full_dataset = full_dataset

    def collate_fn(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {
            "input_ids": [],
            "attention_mask": [],
            "source_image_ids": [],
            "target_image_ids": [],
            "frame_image_ids": [],
            "num_future_frames": [],
            "future_action_segments": [],
        }

        for ex in examples:
            prompt = torch.tensor(ex['idp_prompt_ids'], dtype=torch.long)

            src = torch.tensor(ex['source_image_ids'], dtype=torch.long)
            tgt = torch.tensor(ex['target_image_ids'], dtype=torch.long)

            batch["input_ids"].append(prompt)
            batch["attention_mask"].append(torch.ones(len(prompt), dtype=torch.long))
            batch["source_image_ids"].append(src)
            batch["target_image_ids"].append(tgt)
            frame_ids = ex.get("frame_image_ids")
            batch["frame_image_ids"].append(
                torch.tensor(frame_ids, dtype=torch.long)
                if frame_ids is not None
                else torch.tensor([], dtype=torch.long)
            )
            batch["num_future_frames"].append(
                int(ex.get("num_future_frames", 1))
            )
            raw_segments = ex.get("future_action_segments")
            batch["future_action_segments"].append(
                [torch.tensor(segment, dtype=torch.long) for segment in raw_segments]
                if raw_segments is not None
                else []
            )

        max_len = max(x.size(0) for x in batch["input_ids"])
        padded_ids, padded_mask = [], []

        for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
            pad_len = max_len - ids.size(0)
            if pad_len > 0:
                padded_ids.append(torch.nn.functional.pad(ids, (pad_len, 0), value=tokenizer.pad_token_id))
                padded_mask.append(torch.nn.functional.pad(mask, (pad_len, 0), value=0))
            else:
                padded_ids.append(ids)
                padded_mask.append(mask)

        return {
            "input_ids": torch.stack(padded_ids),
            "attention_mask": torch.stack(padded_mask),
            "source_image_ids": batch["source_image_ids"],
            "target_image_ids": batch["target_image_ids"],
            "frame_image_ids": batch["frame_image_ids"],
            "num_future_frames": batch["num_future_frames"],
            "future_action_segments": batch["future_action_segments"],
        }

    reward_path, ref_path = resolve_standalone_checkpoints(
        model_config.model_name_or_path,
        config.reward_model_path,
        config.ref_model_path,
        config.allow_self_reward,
    )

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")

    print("Initializing FDP Reward Module...")
    reward_module = FDPRewardModule(
        model_path=reward_path,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=torch.bfloat16
    )
    ref_provider = RefModelProvider(
        model_path=ref_path,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=torch.bfloat16,
    )

    print("Initializing Policy Model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2',
        use_cache=False,
        low_cpu_mem_usage=True,
    )
    ensure_token_embeddings(model, tokenizer)

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    tracker = tracker_from_env(
        project="swirl-idm-grpo",
        run_name=config.run_name or Path(config.output_dir).name,
        log_dir=Path(config.output_dir) / "tracking",
        job_type="train",
        tags=["grpo", "idm"],
        config=json_safe({
            "grpo": vars(config),
            "model": vars(model_config),
            "reward_path": reward_path,
            "ref_path": ref_path,
        }),
    )
    try:
        trainer = LiquidGRPOTrainer(
            model=model,
            args=config,
            train_dataset=full_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            reward_funcs=[reward_module],
            ref_model_provider=ref_provider,
            data_collator=collate_fn,
            callbacks=[make_trainer_callback(tracker)],
        )

        print("Starting Training...")
        trainer.train()

        if int(os.environ.get("RANK", 0)) == 0:
            trainer.save_model(config.output_dir)
            tokenizer.save_pretrained(config.output_dir)
        tracker.finish("success")
    except Exception as exc:
        tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise

if __name__ == "__main__":
    main()
