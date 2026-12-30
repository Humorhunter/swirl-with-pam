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
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List

_PY_BIN = str(Path(sys.executable).parent)
if _PY_BIN not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
from experiment_pipeline.common import atomic_write_json, json_safe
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
    arm: str = field(
        default="full",
        metadata={"help": "Pre-registered GRPO arm: two_body, no_pam_reward, full"},
    )
    phases: Optional[str] = field(
        default=None,
        metadata={"help": "Optional locked phase list, e.g. fdm,idm,pam"},
    )
    phase_reward_weights: Optional[str] = field(
        default=None,
        metadata={"help": "Optional JSON mapping of arm/phase to locked reward weights"},
    )
    retention_policy: str = field(
        default="final_only",
        metadata={"help": "Checkpoint retention policy; paper configs lock final_only"},
    )
    deepspeed_config: Optional[str] = field(
        default=None,
        metadata={"help": "Optional DeepSpeed config for GRPO training"},
    )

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

ARM_PHASE_REWARDS = {
    "two_body": {
        "fdm": [("idp", 1.0)],
        "idm": [("fdp", 1.0)],
    },
    "no_pam_reward": {
        "fdm": [("idp", 1.0)],
        "idm": [("fdp", 1.0)],
        "pam": [("fdm_action", 1.0), ("idp", 0.25)],
    },
    "full": {
        "fdm": [("idp", 1.0), ("pam", 1.0)],
        "idm": [("fdp", 1.0), ("pam", 1.0)],
        "pam": [("fdm_action", 1.0), ("idp", 0.25)],
    },
}
ARM_PHASES = {
    "two_body": ("fdm", "idm"),
    "no_pam_reward": ("fdm", "idm", "pam"),
    "full": ("fdm", "idm", "pam"),
}
REWARD_ROLE_PATHS = {
    "idp": "idm_checkpoint",
    "fdp": "fdm_checkpoint",
    "pam": "pam_checkpoint",
    "fdm_action": "fdm_checkpoint",
}


def arm_phases(arm: str) -> tuple[str, ...]:
    if arm not in ARM_PHASES:
        raise ValueError(
            f"unknown three-body arm {arm!r}; expected one of {sorted(ARM_PHASES)}"
        )
    return ARM_PHASES[arm]


def validate_locked_protocol(config: ThreeBodyConfig) -> None:
    phases = list(arm_phases(config.arm))
    if config.phases is not None:
        declared = [item.strip() for item in str(config.phases).split(",") if item.strip()]
        if declared != phases:
            raise ValueError(
                f"phase list {declared} does not match locked arm {config.arm} phases {phases}"
            )
    if config.phase_reward_weights is not None:
        declared = json.loads(config.phase_reward_weights)
        if not isinstance(declared, dict):
            raise ValueError("phase_reward_weights must be a JSON object")
        expected = {
            phase: [[key, float(weight)] for key, weight in specs]
            for phase, specs in ARM_PHASE_REWARDS[config.arm].items()
        }
        normalized = {
            str(phase): [[str(key), float(weight)] for key, weight in specs]
            for phase, specs in declared.items()
        }
        if normalized != expected:
            raise ValueError(
                f"phase_reward_weights do not match locked arm {config.arm} weights {expected}"
            )
    if config.retention_policy != "final_only":
        raise ValueError(
            f"unsupported paper retention policy {config.retention_policy!r}; expected 'final_only'"
        )


def phase_reward_specs(arm: str, phase: str) -> list[tuple[str, float]]:
    if arm not in ARM_PHASE_REWARDS:
        raise ValueError(f"unknown three-body arm {arm!r}")
    if phase not in ARM_PHASE_REWARDS[arm]:
        raise ValueError(f"phase {phase!r} is not in arm {arm!r}")
    return list(ARM_PHASE_REWARDS[arm][phase])


def checkpoint_fingerprint(path: str) -> str | None:
    root = Path(path)
    if not root.exists():
        return None
    if root.is_file():
        files = [root]
    else:
        files = sorted(
            list(root.rglob("*.safetensors"))
            + list(root.rglob("*.bin"))
            + list(root.rglob("*.pt"))
            + list(root.rglob("*.pth"))
        )
    if not files:
        return None
    digest = hashlib.sha256()
    for file_path in files:
        stat = file_path.stat()
        digest.update(str(file_path.relative_to(root) if root.is_dir() else file_path.name).encode())
        digest.update(str(stat.st_size).encode())
        with file_path.open("rb") as handle:
            digest.update(handle.read(65536))
            handle.seek(max(0, stat.st_size - 65536))
            digest.update(handle.read(65536))
    return digest.hexdigest()


def validate_role_initialization(config: ThreeBodyConfig) -> dict:
    phases = arm_phases(config.arm)
    required = ["fdm", "idm"]
    if "pam" in phases:
        required.append("pam")
    paths = {
        "fdm": config.fdm_checkpoint,
        "idm": config.idm_checkpoint,
        "pam": config.pam_checkpoint,
    }
    resolved = {
        role: os.path.realpath(os.path.abspath(str(paths[role])))
        for role in required
    }
    for index, left in enumerate(required):
        for right in required[index + 1 :]:
            if resolved[left] == resolved[right]:
                raise ValueError(
                    f"role initialization paths for {left} and {right} are identical: "
                    f"{resolved[left]}"
                )
    fingerprints = {
        role: checkpoint_fingerprint(resolved[role]) for role in required
    }
    for index, left in enumerate(required):
        for right in required[index + 1 :]:
            if (
                fingerprints[left] is not None
                and fingerprints[left] == fingerprints[right]
            ):
                raise ValueError(
                    f"role initialization weights for {left} and {right} have "
                    f"identical fingerprint {fingerprints[left]}"
                )
    return {
        "arm": config.arm,
        "required_roles": required,
        "resolved_paths": resolved,
        "fingerprints": fingerprints,
    }


def validate_phase_checkpoints(policy_path: str, reward_paths: list[str]) -> dict:
    resolved_policy = os.path.realpath(os.path.abspath(str(policy_path)))
    resolved_rewards = [
        os.path.realpath(os.path.abspath(str(path))) for path in reward_paths
    ]
    if resolved_policy in resolved_rewards:
        raise ValueError(
            f"reward checkpoint equals policy checkpoint: {resolved_policy}"
        )
    if len(set(resolved_rewards)) != len(resolved_rewards):
        raise ValueError("duplicate reward checkpoints within phase")
    policy_fp = checkpoint_fingerprint(resolved_policy)
    reward_fps = [checkpoint_fingerprint(path) for path in resolved_rewards]
    for index, fingerprint in enumerate(reward_fps):
        if fingerprint is not None and policy_fp == fingerprint:
            raise ValueError(
                "reward checkpoint weight fingerprint equals policy checkpoint"
            )
    for index, fingerprint in enumerate(reward_fps):
        if fingerprint is None:
            continue
        for other in range(index + 1, len(reward_fps)):
            if reward_fps[other] == fingerprint:
                raise ValueError("duplicate reward weight fingerprint within phase")
    return {
        "policy_path": resolved_policy,
        "reward_paths": resolved_rewards,
        "policy_fingerprint": policy_fp,
        "reward_fingerprints": reward_fps,
    }


def build_reward_modules(
    config: ThreeBodyConfig,
    phase: str,
    tokenizer,
    device,
    tracker=None,
) -> tuple[list, list[tuple[str, float]], dict]:
    specs = phase_reward_specs(config.arm, phase)
    reward_paths = [
        str(getattr(config, REWARD_ROLE_PATHS[key])) for key, _ in specs
    ]
    phase_check = validate_phase_checkpoints(
        _phase_policy_path(config, phase), reward_paths
    )
    modules = []
    for key, _weight in specs:
        model_path = str(getattr(config, REWARD_ROLE_PATHS[key]))
        if key == "idp":
            modules.append(
                IDPRewardModule(
                    model_path=model_path,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                    frame_token_length=1024,
                )
            )
        elif key == "fdp":
            modules.append(
                FDPRewardModule(
                    model_path=model_path,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                )
            )
        elif key == "pam":
            modules.append(
                PAMRewardModule(
                    model_path=model_path,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                )
            )
        elif key == "fdm_action":
            modules.append(
                FDMActionRewardModule(
                    model_path=model_path,
                    tokenizer=tokenizer,
                    device=device,
                    torch_dtype=torch.bfloat16,
                )
            )
        else:
            raise ValueError(f"unknown reward key {key!r}")
    return modules, specs, phase_check


def _phase_policy_path(config: ThreeBodyConfig, phase: str) -> str:
    if phase == "fdm":
        return str(config.fdm_checkpoint)
    if phase == "idm":
        return str(config.idm_checkpoint)
    if phase == "pam":
        return str(config.pam_checkpoint)
    raise ValueError(f"unknown phase {phase!r}")


def cleanup_trainer_checkpoints(output_dir: Path) -> list[str]:
    removed = []
    for path in output_dir.glob("checkpoint-*"):
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(str(path))
    return removed


def cleanup_previous_iteration_checkpoint(
    output_root: str | Path, phase: str, iteration: int
) -> Optional[str]:
    if iteration <= 0:
        return None
    previous = Path(output_root) / f"{phase}_iter{iteration - 1}"
    if previous.is_dir():
        shutil.rmtree(previous)
        return str(previous)
    return None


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
        "future_action_ids": batch["action_input_ids"],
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
    if config.arm not in ARM_PHASES:
        raise ValueError(f"unknown three-body arm: {config.arm!r}")
    if phase not in arm_phases(config.arm):
        raise ValueError(f"phase {phase!r} is disabled for arm {config.arm!r}")
    tracker.phase = phase
    tracker.log(f"Starting {phase.upper()} training for arm {config.arm}")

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
    role_audit = validate_role_initialization(config)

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

    reward_modules, reward_specs, phase_check = build_reward_modules(
        config, phase, tokenizer, device, tracker
    )

    # data collator
    data_collator = lambda examples: collate_fn(examples, tokenizer, phase)

    # GRPO 训练配置
    from trl import GRPOConfig
    grpo_config = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=config.steps_per_phase,
        per_device_train_batch_size=config.per_device_batch_size,
        num_generations=config.num_generations,
        generation_batch_size=config.num_generations,
        learning_rate=config.learning_rate,
        beta=config.beta,
        logging_steps=1,
        save_strategy="steps" if config.resume_from_checkpoint else "no",
        save_steps=config.steps_per_phase,
        save_total_limit=2,
        report_to="none",
        bf16=True,
        gradient_checkpointing=config.gradient_checkpointing,
        dataloader_num_workers=0,
        warmup_steps=10,
        lr_scheduler_type="constant",
        run_name=output_subdir,
        deepspeed=config.deepspeed_config,
    )
    # GRPOConfig does not expose chunk_size / IDM-specific decoding fields.
    for name in ("chunk_size", "max_completion_length", "our_temperature",
                 "our_top_p", "our_top_k"):
        setattr(grpo_config, name, getattr(config, name))

    trainer_cls = ImageGRPOTrainer if phase == "fdm" else TextGRPOTrainer
    weights = [float(weight) for _key, weight in reward_specs]
    if len(weights) != len(reward_modules):
        raise ValueError("reward weights do not match reward modules")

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
        tags=["three_body", config.arm, phase],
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
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        trainer.train(
            resume_from_checkpoint=config.resume_from_checkpoint or None
        )
        peak_gpu_memory_gb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
            if torch.cuda.is_available()
            else None
        )

        # Save on every rank: HF/Accelerate handles the main-process write and
        # waits for all ranks.  Returning a path on every rank avoids the old
        # non-rank0 UnboundLocalError.
        final_dir = output_dir / "final"
        trainer.save_model(str(final_dir))
        if global_rank == 0:
            tokenizer.save_pretrained(str(final_dir))
            removed = cleanup_trainer_checkpoints(output_dir)
            removed_previous = cleanup_previous_iteration_checkpoint(
                config.output_dir, phase, tracker.iteration
            )
            generated_tokens = int(getattr(trainer, "_audit_generated_tokens", 0))
            generated_sequences = int(
                getattr(trainer, "_audit_generated_sequences", 0)
            )
            zero_groups = int(getattr(trainer, "_audit_zero_std_groups", 0))
            total_groups = int(getattr(trainer, "_audit_total_groups", 0))
            unique_sum = float(getattr(trainer, "_audit_unique_plan_sum", 0.0))
            batches = int(getattr(trainer, "_audit_batches", 0))
            phase_audit = {
                "arm": config.arm,
                "phase": phase,
                "iteration": int(tracker.iteration),
                "policy_path": str(model_path),
                "final_checkpoint": str(final_dir),
                "checkpoint_fingerprint": checkpoint_fingerprint(str(final_dir)),
                "optimizer_steps": int(getattr(trainer.state, "global_step", 0)),
                "target_optimizer_steps": int(config.steps_per_phase),
                "peak_gpu_memory_gb": peak_gpu_memory_gb,
                "generated_tokens": generated_tokens,
                "generated_sequences": generated_sequences,
                "mean_completion_tokens": (
                    generated_tokens / generated_sequences
                    if generated_sequences
                    else None
                ),
                "zero_variance_groups": zero_groups,
                "total_groups": total_groups,
                "zero_variance_group_fraction": (
                    zero_groups / total_groups if total_groups else None
                ),
                "completion_unique_fraction_mean": (
                    unique_sum / batches if batches else None
                ),
                "reward_components": [
                    {
                        "key": key,
                        "weight": float(weight),
                        "checkpoint_path": str(
                            getattr(config, REWARD_ROLE_PATHS[key])
                        ),
                    }
                    for key, weight in reward_specs
                ],
                "role_initialization": role_audit,
                "phase_checkpoint_check": phase_check,
                "removed_trainer_checkpoints": removed,
                "removed_previous_iteration_checkpoint": removed_previous,
                "deepspeed_config": config.deepspeed_config,
            }
            atomic_write_json(output_dir / "phase_audit.json", phase_audit)
            exp_tracker.log(
                {
                    "audit/optimizer_steps": phase_audit["optimizer_steps"],
                    "audit/generated_tokens": generated_tokens,
                    "audit/zero_variance_group_fraction": phase_audit[
                        "zero_variance_group_fraction"
                    ]
                    or 0.0,
                    "audit/completion_unique_fraction_mean": phase_audit[
                        "completion_unique_fraction_mean"
                    ]
                    or 0.0,
                },
                step=phase_audit["optimizer_steps"],
            )
            tracker.log(f"Saved {phase.upper()} checkpoint to {final_dir}")
        exp_tracker.finish("success")
        if getattr(trainer, "is_deepspeed_enabled", False):
            engine = getattr(trainer, "model_wrapped", None)
            if engine is not None and hasattr(engine, "destroy"):
                engine.destroy()
            trainer.optimizer = None
            trainer.lr_scheduler = None
            trainer.model = None
            trainer.model_wrapped = None
    except Exception as exc:
        exp_tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise

    del trainer, model, ref_provider, reward_modules, exp_tracker
    del full_dataset, data_collator, tokenizer
    gc.collect()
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
    validate_locked_protocol(config)
    phases = arm_phases(config.arm)
    role_init_audit = validate_role_initialization(config)
    tracker.log(
        f"arm={config.arm} phases={list(phases)} role_inits={role_init_audit['resolved_paths']}"
    )

    for iteration in range(config.num_iterations):
        tracker.iteration = iteration
        tracker.log(f"=== Iteration {iteration + 1}/{config.num_iterations} ===")
        for phase in phases:
            new_checkpoint = train_phase(config, phase, tracker)
            if phase == "fdm":
                config.fdm_checkpoint = new_checkpoint
            elif phase == "idm":
                config.idm_checkpoint = new_checkpoint
            elif phase == "pam":
                config.pam_checkpoint = new_checkpoint
        tracker.log(f"=== Iteration {iteration + 1} complete ===")
        tracker.log(f"  FDM: {config.fdm_checkpoint}")
        tracker.log(f"  IDM: {config.idm_checkpoint}")
        if "pam" in phases:
            tracker.log(f"  PAM: {config.pam_checkpoint}")

    print(f"\n[ThreeBody] Training complete. Arm: {config.arm}")
    print(f"  Phases: {list(phases)}")
    print(f"  FDM: {config.fdm_checkpoint}")
    print(f"  IDM: {config.idm_checkpoint}")
    if "pam" in phases:
        print(f"  PAM: {config.pam_checkpoint}")


if __name__ == "__main__":
    main()
