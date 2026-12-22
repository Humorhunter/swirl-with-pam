#!/usr/bin/env python3
"""
ThreeBody 三体互推训练调度器。

训练流程（每轮迭代）:
  Phase A: 训练 FDM  (model=FDM, reward=IDM+PAM)
  Phase B: 训练 IDM  (model=IDM, reward=FDM+PAM)
  Phase C: 训练 PAM  (model=PAM, reward=IDP，使用独立的观测帧 prompt)

每个 Phase 使用 GRPO 训练一个模型，另外两个作为冻结的奖励模型。
模型权重在 Phase 间传递（上次训练的模型成为下一次的奖励模型）。
"""

import gc
import os
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser
from datasets import load_from_disk

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from grpo.grpo_trainer import LiquidGRPOTrainer as ImageGRPOTrainer
from utils import ensure_token_embeddings
from grpo_idp.grpo_trainer import LiquidGRPOTrainer as TextGRPOTrainer
from grpo_idp.reward_module import FDPRewardModule
from data.split_guard import assert_not_test_split_path
from grpo.ref_model import RefModelProvider
from grpo.reward_module import IDPRewardModule
from grpo.pam_module import PAMRewardModule
from grpo.fdm_reward import FDMActionRewardModule
from experiment_pipeline.common import json_safe
from experiment_pipeline.tracking import make_trainer_callback, tracker_from_env


@dataclass
class ThreeBodyConfig:
    """三体互推训练配置"""
    # 模型路径
    base_model_path: str = field(metadata={"help": "Base checkpoint for all three models"})

    # 数据路径（每个模型可指定不同数据集）
    fdm_dataset_paths: List[str] = field(default_factory=list)
    idm_dataset_paths: List[str] = field(default_factory=list)
    pam_dataset_paths: List[str] = field(default_factory=list)
    eval_dataset_path: Optional[str] = field(default=None)

    # 训练参数
    output_dir: str = field(default="./output/three_body")
    num_iterations: int = field(default=3, metadata={"help": "Number of full three-body cycles"})
    steps_per_phase: int = field(default=100, metadata={"help": "Training steps per phase"})
    per_device_batch_size: int = field(default=1)
    num_generations: int = field(default=8)
    chunk_size: int = field(default=2)
    learning_rate: float = field(default=1e-6)
    beta: float = field(default=0.04)
    gen_len: int = field(default=2, metadata={"help": "Number of future frames FDM generates"})
    gradient_checkpointing: bool = field(default=False)
    max_completion_length: int = field(default=128)
    our_temperature: float = field(default=0.8)
    our_top_p: float = field(default=0.9)
    our_top_k: Optional[int] = field(default=None)
    reward_weights: List[float] = field(default_factory=lambda: [1.0, 1.0])
    resume_from_checkpoint: bool = field(
        default=False,
        metadata={"help": "Resume each phase from the latest checkpoint in its output directory"},
    )
    seed: int = field(default=42)

    # 路径
    fdm_checkpoint: Optional[str] = field(default=None)
    idm_checkpoint: Optional[str] = field(default=None)
    pam_checkpoint: Optional[str] = field(default=None)

    def __post_init__(self):
        if not self.fdm_checkpoint:
            self.fdm_checkpoint = self.base_model_path
        if not self.idm_checkpoint:
            self.idm_checkpoint = self.base_model_path
        if not self.pam_checkpoint:
            self.pam_checkpoint = self.base_model_path


def create_grpo_config(output_dir: str, steps: int, lr: float, beta: float,
                       batch_size: int, num_gen: int, chunk: int, gen_len: int):
    """创建一个轻量 GRPO 配置对象"""
    from dataclasses import dataclass

    @dataclass
    class GRPOArgs:
        output_dir: str = output_dir
        max_steps: int = steps
        per_device_train_batch_size: int = batch_size
        num_generations: int = num_gen
        chunk_size: int = chunk
        learning_rate: float = lr
        beta: float = beta
        gen_len: int = gen_len
        logging_steps: int = 1
        save_steps: int = steps
        report_to: str = "none"
        use_vllm: bool = False
        bf16: bool = True
        gradient_checkpointing: bool = True
        dataloader_num_workers: int = 1
        ddp_find_unused_parameters: bool = False
        warmup_steps: int = 10
        lr_scheduler_type: str = "constant"
        run_name: str = ""

    return GRPOArgs(
        output_dir=output_dir,
        max_steps=steps,
        per_device_train_batch_size=batch_size,
        num_generations=num_gen,
        chunk_size=chunk,
        learning_rate=lr,
        beta=beta,
        gen_len=gen_len,
        run_name=os.path.basename(output_dir),
    )


PHASE_PROMPT_KEYS = {
    "fdm": "fdp_prompt_ids",
    "idm": "idp_prompt_ids",
    "pam": "pam_prompt_ids",
}
PHASE_TASKS = {
    "fdm": "trajectory_fdm",
    "idm": "trajectory_idm",
    "pam": "trajectory_pam",
}


def collate_fn(examples: List[dict], tokenizer, phase: str) -> dict:
    """Phase-aware collate.

    FDM needs prompt + true future actions.  IDM/PAM are text policies but
    the frozen FDP reward currently also needs image pairs, so their samples
    carry source/target image ids.
    """
    if phase not in PHASE_PROMPT_KEYS:
        raise ValueError(f"Unknown phase: {phase}")

    prompt_key = PHASE_PROMPT_KEYS[phase]
    batch = {"input_ids": [], "attention_mask": [], "action_input_ids": []}
    needs_images = phase in ("idm", "pam")
    needs_frame_sequence = phase in ("idm", "pam")
    needs_reward_prompt = phase == "pam"
    needs_fdm_reward = phase == "pam"
    if needs_images:
        batch["source_image_ids"] = []
        batch["target_image_ids"] = []
    if needs_frame_sequence:
        batch["frame_image_ids"] = []
        batch["num_future_frames"] = []
    if needs_fdm_reward:
        batch["future_image_ids"] = []
        batch["num_past_frames"] = []
        batch["past_actions"] = []
    needs_action_segments = phase in ("idm", "pam")
    if needs_action_segments:
        batch["future_action_segments"] = []
    if needs_reward_prompt:
        batch["reward_prompt_ids"] = []
        batch["reward_prompt_mask"] = []

    for ex in examples:
        if prompt_key not in ex:
            raise KeyError(
                f"No {prompt_key} in {PHASE_TASKS[phase]} sample: {list(ex.keys())}"
            )

        prompt = torch.tensor(ex[prompt_key], dtype=torch.long)
        action = torch.tensor(ex["future_action_ids"], dtype=torch.long)

        batch["input_ids"].append(prompt)
        batch["attention_mask"].append(torch.ones(len(prompt), dtype=torch.long))
        batch["action_input_ids"].append(action)

        if needs_reward_prompt:
            if "reward_prompt_ids" not in ex:
                raise KeyError(
                    "PAM sample lacks reward_prompt_ids; rebuild trajectory data "
                    "so the IDM reward has an image prompt"
                )
            reward_prompt = torch.tensor(ex["reward_prompt_ids"], dtype=torch.long)
            batch["reward_prompt_ids"].append(reward_prompt)
            batch["reward_prompt_mask"].append(
                torch.ones(len(reward_prompt), dtype=torch.long)
            )

        if needs_images:
            if "source_image_ids" not in ex or "target_image_ids" not in ex:
                raise KeyError(
                    f"{PHASE_TASKS[phase]} sample lacks source/target_image_ids"
                )
            batch["source_image_ids"].append(
                torch.tensor(ex["source_image_ids"], dtype=torch.long)
            )
            batch["target_image_ids"].append(
                torch.tensor(ex["target_image_ids"], dtype=torch.long)
            )
        if needs_frame_sequence:
            frame_ids = ex.get("frame_image_ids")
            batch["frame_image_ids"].append(
                torch.tensor(frame_ids, dtype=torch.long)
                if frame_ids is not None
                else torch.tensor([], dtype=torch.long)
            )
            batch["num_future_frames"].append(
                int(ex.get("num_future_frames", 1))
            )
        if needs_action_segments:
            raw_segments = ex.get("future_action_segments")
            batch["future_action_segments"].append(
                [torch.tensor(segment, dtype=torch.long) for segment in raw_segments]
                if raw_segments is not None
                else []
            )
        if needs_fdm_reward:
            future_ids = ex.get("future_image_ids")
            if future_ids is None:
                raise KeyError(
                    "PAM sample lacks future_image_ids; rebuild trajectory data "
                    "for the action-conditioned FDM reward"
                )
            batch["future_image_ids"].append(
                torch.tensor(future_ids, dtype=torch.long)
            )
            batch["num_past_frames"].append(
                int(ex.get("num_past_frames", 0))
            )
            batch["past_actions"].append(list(ex.get("past_actions", [])))

    # left-pad to equal prompt length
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

    result = {
        "input_ids": torch.stack(padded_ids),
        "attention_mask": torch.stack(padded_mask),
        "action_input_ids": batch["action_input_ids"],
    }
    if needs_images:
        result["source_image_ids"] = batch["source_image_ids"]
        result["target_image_ids"] = batch["target_image_ids"]
    if needs_frame_sequence:
        result["frame_image_ids"] = batch["frame_image_ids"]
        result["num_future_frames"] = batch["num_future_frames"]
    if needs_fdm_reward:
        result["future_image_ids"] = batch["future_image_ids"]
        result["num_past_frames"] = batch["num_past_frames"]
        result["past_actions"] = batch["past_actions"]
    if needs_action_segments:
        result["future_action_segments"] = batch["future_action_segments"]

    if needs_reward_prompt:
        reward_max_len = max(x.size(0) for x in batch["reward_prompt_ids"])
        reward_ids, reward_mask = [], []
        for ids, mask in zip(
            batch["reward_prompt_ids"], batch["reward_prompt_mask"]
        ):
            pad_len = reward_max_len - ids.size(0)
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
        result["reward_prompt_ids"] = torch.stack(reward_ids)
        result["reward_prompt_mask"] = torch.stack(reward_mask)

    return result


class ProgressTracker:
    """记录三体互推的进度"""
    def __init__(self):
        self.iteration = 0
        self.phase = ""
        self.fdm_step = 0
        self.idm_step = 0
        self.pam_step = 0

    def log(self, msg):
        print(f"\n[ThreeBody] iter={self.iteration} phase={self.phase} | {msg}", flush=True)


def train_phase(config: ThreeBodyConfig, phase: str, tracker: ProgressTracker):
    """
    执行一个训练阶段。

    Args:
        phase: "fdm", "idm", 或 "pam"
    """
    tracker.phase = phase
    tracker.log(f"Starting {phase.upper()} training")

    # 选择模型和数据集
    if phase == "fdm":
        model_path = config.fdm_checkpoint
        dataset_paths = config.fdm_dataset_paths
        output_subdir = f"fdm_iter{tracker.iteration}"
    elif phase == "idm":
        model_path = config.idm_checkpoint
        dataset_paths = config.idm_dataset_paths
        output_subdir = f"idm_iter{tracker.iteration}"
    elif phase == "pam":
        model_path = config.pam_checkpoint
        dataset_paths = config.pam_dataset_paths
        output_subdir = f"pam_iter{tracker.iteration}"
    else:
        raise ValueError(f"Unknown phase: {phase}")

    output_dir = Path(config.output_dir) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_path, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))

    # load dataset
    if global_rank == 0:
        tracker.log(f"Loading datasets for {phase} from {dataset_paths}")

    full_dataset = None
    for path in dataset_paths:
        assert_not_test_split_path(path)
        try:
            d = load_from_disk(path)
            if full_dataset is None:
                full_dataset = d
            else:
                from datasets import concatenate_datasets
                full_dataset = concatenate_datasets([full_dataset, d])
        except Exception as e:
            if global_rank == 0:
                tracker.log(f"[Error] Failed to load {path}: {e}")

    if full_dataset is None:
        raise RuntimeError("No datasets loaded")

    if world_size > 1:
        full_dataset = full_dataset.shard(num_shards=world_size, index=global_rank)

    # load trainable model
    if global_rank == 0:
        tracker.log(f"Loading {phase.upper()} model from {model_path}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2',
        use_cache=False,
        low_cpu_mem_usage=True,
    )
    ensure_token_embeddings(model, tokenizer)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    device = torch.device(f"cuda:{local_rank}")

    ref_provider = RefModelProvider(
        model_path=model_path,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=torch.bfloat16,
    )

    # load reward models (the other two)
    reward_modules = []

    # Reward routing.  FDM uses frozen IDM + PAM.  IDM uses frozen FDP + PAM.
    # PAM uses the action-conditioned FDM reward and, when available, IDP on
    # observed frames.  The frozen PAM prior is only a fallback when no FDM
    # checkpoint exists.
    if phase == "fdm":
        reward_modules = [
            IDPRewardModule(
                model_path=config.idm_checkpoint,
                tokenizer=tokenizer,
                device=device,
                torch_dtype=torch.bfloat16,
                frame_token_length=1024,
            ),
            PAMRewardModule(
                model_path=config.pam_checkpoint,
                tokenizer=tokenizer,
                device=device,
                torch_dtype=torch.bfloat16,
            ),
        ]
    elif phase == "idm":
        reward_modules = [
            PAMRewardModule(
                model_path=config.pam_checkpoint,
                tokenizer=tokenizer,
                device=device,
                torch_dtype=torch.bfloat16,
            )
        ]
        if config.fdm_checkpoint:
            reward_modules.insert(
                0,
                FDPRewardModule(
                    model_path=config.fdm_checkpoint,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                ),
            )
    elif phase == "pam":
        if config.fdm_checkpoint:
            reward_modules = [
                FDMActionRewardModule(
                    model_path=config.fdm_checkpoint,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                )
            ]
            if config.idm_checkpoint:
                reward_modules.append(
                    IDPRewardModule(
                        model_path=config.idm_checkpoint,
                        tokenizer=tokenizer,
                        device=device,
                        torch_dtype=torch.bfloat16,
                        frame_token_length=1024,
                    )
                )
        elif config.idm_checkpoint:
            reward_modules = [
                IDPRewardModule(
                    model_path=config.idm_checkpoint,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                    frame_token_length=1024,
                )
            ]
        else:
            reward_modules = [
                PAMRewardModule(
                    model_path=config.pam_checkpoint,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                )
            ]

    # data collator
    data_collator = lambda examples: collate_fn(examples, tokenizer, phase)

    # GRPO 训练配置
    from trl import GRPOConfig
    grpo_config = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=config.steps_per_phase,
        per_device_train_batch_size=config.per_device_batch_size,
        num_generations=config.num_generations,
        learning_rate=config.learning_rate,
        beta=config.beta,
        logging_steps=1,
        save_steps=config.steps_per_phase,
        save_total_limit=2,
        report_to="none",
        bf16=True,
        gradient_checkpointing=config.gradient_checkpointing,
        dataloader_num_workers=1,
        warmup_steps=10,
        lr_scheduler_type="constant",
        run_name=output_subdir,
    )
    # GRPOConfig does not expose chunk_size / IDM-specific decoding fields.
    for name in ("chunk_size", "max_completion_length", "our_temperature",
                 "our_top_p", "our_top_k"):
        setattr(grpo_config, name, getattr(config, name))

    trainer_cls = ImageGRPOTrainer if phase == "fdm" else TextGRPOTrainer
    weights = list(config.reward_weights)
    if len(weights) < len(reward_modules):
        weights += [1.0] * (len(reward_modules) - len(weights))
    weights = weights[: len(reward_modules)]

    trainer_kwargs = {
        "reward_weights": weights,
        "ref_model_provider": ref_provider,
    }
    if phase == "fdm":
        trainer_kwargs["gen_len"] = config.gen_len

    exp_tracker = tracker_from_env(
        project="swirl-three-body",
        run_name=f"{phase}_iter{tracker.iteration}",
        log_dir=output_dir / "tracking",
        job_type="train",
        group=f"three_body_iter_{tracker.iteration}",
        tags=["three_body", phase],
        config=json_safe(vars(config)),
    )
    try:
        trainer = trainer_cls(
            model=model,
            args=grpo_config,
            train_dataset=full_dataset,
            processing_class=tokenizer,
            reward_funcs=reward_modules,
            data_collator=data_collator,
            callbacks=[make_trainer_callback(exp_tracker)],
            **trainer_kwargs,
        )

        if global_rank == 0:
            tracker.log(f"Starting {phase.upper()} training for {config.steps_per_phase} steps")

        trainer.train(
            resume_from_checkpoint=config.resume_from_checkpoint or None
        )

        # Save on every rank: HF/Accelerate handles the main-process write and
        # waits for all ranks.  Returning a path on every rank avoids the old
        # non-rank0 UnboundLocalError.
        final_dir = output_dir / "final"
        trainer.save_model(str(final_dir))
        if global_rank == 0:
            tokenizer.save_pretrained(str(final_dir))
            tracker.log(f"Saved {phase.upper()} checkpoint to {final_dir}")
        exp_tracker.finish("success")
    except Exception as exc:
        exp_tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise

    del trainer, model, ref_provider, reward_modules, exp_tracker
    gc.collect()
    torch.cuda.empty_cache()

    # update checkpoint path for next iteration
    return str(final_dir)


def main():
    parser = HfArgumentParser(ThreeBodyConfig)
    config = parser.parse_args_into_dataclasses()[0]
    from transformers import set_seed
    set_seed(config.seed)

    tracker = ProgressTracker()

    for iteration in range(config.num_iterations):
        tracker.iteration = iteration
        tracker.log(f"=== Iteration {iteration + 1}/{config.num_iterations} ===")

        # Phase A: Train FDM
        new_fdm = train_phase(config, "fdm", tracker)
        config.fdm_checkpoint = new_fdm

        # Phase B: Train IDM
        new_idm = train_phase(config, "idm", tracker)
        config.idm_checkpoint = new_idm

        # Phase C: Train PAM
        new_pam = train_phase(config, "pam", tracker)
        config.pam_checkpoint = new_pam

        tracker.log(f"=== Iteration {iteration + 1} complete ===")
        tracker.log(f"  FDM: {config.fdm_checkpoint}")
        tracker.log(f"  IDM: {config.idm_checkpoint}")
        tracker.log(f"  PAM: {config.pam_checkpoint}")

    print(f"\n[ThreeBody] Training complete. Final checkpoints:")
    print(f"  FDM: {config.fdm_checkpoint}")
    print(f"  IDM: {config.idm_checkpoint}")
    print(f"  PAM: {config.pam_checkpoint}")


if __name__ == "__main__":
    main()
