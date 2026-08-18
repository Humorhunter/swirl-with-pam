#!/usr/bin/env python3
"""
ThreeBody 三体互推训练调度器。

训练流程（每轮迭代）:
  Phase A: 训练 FDM  (model=FDM, reward=IDM+PAM)
  Phase B: 训练 IDM  (model=IDM, reward=FDM+PAM)
  Phase C: 训练 PAM  (model=PAM, reward=FDM+IDM)

每个 Phase 使用 GRPO 训练一个模型，另外两个作为冻结的奖励模型。
模型权重在 Phase 间传递（上次训练的模型成为下一次的奖励模型）。
"""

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

from grpo.grpo_trainer import LiquidGRPOTrainer
from grpo.reward_module import IDPRewardModule
from grpo.pam_module import PAMRewardModule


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
    chunk_size: int = field(default=4)
    learning_rate: float = field(default=1e-6)
    beta: float = field(default=0.04)
    gradient_checkpointing: bool = field(default=True)
    gen_len: int = field(default=2, metadata={"help": "Number of future frames FDM generates"})
    start_phase: str = field(default="fdm", metadata={"help": "Phase to start from: fdm, idm, or pam"})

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
        report_to: str = "wandb"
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


def collate_fn(examples: List[dict], tokenizer) -> dict:
    """标准 collate 函数，支持 fdp_prompt_ids / idp_prompt_ids / pam_prompt_ids"""
    batch = {"input_ids": [], "attention_mask": [], "action_input_ids": []}

    for ex in examples:
        # 尝试不同 key 名
        prompt_key = None
        for key in ["fdp_prompt_ids", "idp_prompt_ids", "pam_prompt_ids"]:
            if key in ex:
                prompt_key = key
                break

        if prompt_key is None:
            raise KeyError(f"No prompt key found in sample: {ex.keys()}")

        prompt = torch.tensor(ex[prompt_key], dtype=torch.long)
        action = torch.tensor(ex["action_ids"], dtype=torch.long)

        batch["input_ids"].append(prompt)
        batch["attention_mask"].append(torch.ones(len(prompt), dtype=torch.long))
        batch["action_input_ids"].append(action)

    # left-pad 到相同长度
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
        "action_input_ids": batch["action_input_ids"],
    }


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
        prompt_key = "fdp_prompt_ids"
    elif phase == "idm":
        model_path = config.idm_checkpoint
        dataset_paths = config.idm_dataset_paths
        output_subdir = f"idm_iter{tracker.iteration}"
        prompt_key = "idp_prompt_ids"
    elif phase == "pam":
        model_path = config.pam_checkpoint
        dataset_paths = config.pam_dataset_paths
        output_subdir = f"pam_iter{tracker.iteration}"
        prompt_key = "pam_prompt_ids"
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

    print(f"[DEBUG] rank={global_rank} local_rank={local_rank} CUDA_VISIBLE={os.environ.get('CUDA_VISIBLE_DEVICES')} cuda:{local_rank} count={torch.cuda.device_count()}", flush=True)

    # load dataset
    if global_rank == 0:
        tracker.log(f"Loading datasets for {phase} from {dataset_paths}")

    full_dataset = None
    for path in dataset_paths:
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
    model.resize_token_embeddings(264192)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # load reward models (the other two)
    reward_modules = []
    device = torch.device(f"cuda:{local_rank}")

    if phase != "idm":
        # 加载冻结的 IDM 作为奖励
        idm_reward = IDPRewardModule(
            model_path=config.idm_checkpoint,
            tokenizer=tokenizer,
            device=device,
            torch_dtype=torch.bfloat16,
            frame_token_length=1024,
        )
        reward_modules.append(idm_reward)

    if phase != "pam":
        # 加载冻结的 PAM 作为奖励
        pam_reward = PAMRewardModule(
            model_path=config.pam_checkpoint,
            tokenizer=tokenizer,
            device=device,
            torch_dtype=torch.bfloat16,
        )
        reward_modules.append(pam_reward)

    if not reward_modules:
        # 如果没有任何奖励模块（不应该发生），使用自身
        reward_modules = [IDPRewardModule(
            model_path=model_path, tokenizer=tokenizer,
            device=device, torch_dtype=torch.bfloat16,
        )]

    # data collator
    data_collator = lambda examples: collate_fn(examples, tokenizer)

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
        report_to="wandb",
        bf16=True,
        gradient_checkpointing=config.gradient_checkpointing,
        dataloader_num_workers=1,
        warmup_steps=10,
        lr_scheduler_type="constant",
        optim="adafactor",
        run_name=output_subdir,
    )

    # trainer
    trainer = LiquidGRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=full_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_modules,
        data_collator=data_collator,
        gen_len=config.gen_len if phase == "fdm" else 1,
        chunk_size=config.chunk_size,
    )

    if global_rank == 0:
        tracker.log(f"Starting {phase.upper()} training for {config.steps_per_phase} steps")

    trainer.train()

    # save model
    final_dir = output_dir / "final"
    if global_rank == 0:
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        tracker.log(f"Saved {phase.upper()} checkpoint to {final_dir}")

    # update checkpoint path for next iteration
    return str(final_dir)


def main():
    parser = HfArgumentParser(ThreeBodyConfig)
    config = parser.parse_args_into_dataclasses()[0]

    tracker = ProgressTracker()

    for iteration in range(config.num_iterations):
        tracker.iteration = iteration
        tracker.log(f"=== Iteration {iteration + 1}/{config.num_iterations} ===")

        # Phase A: Train FDM (skip if start_phase is later)
        if config.start_phase in ("fdm",):
            new_fdm = train_phase(config, "fdm", tracker)
            config.fdm_checkpoint = new_fdm
        else:
            tracker.log(f"Skipping FDM (start_phase={config.start_phase})")

        # Phase B: Train IDM (skip if start_phase is later)
        if config.start_phase in ("fdm", "idm"):
            new_idm = train_phase(config, "idm", tracker)
            config.idm_checkpoint = new_idm
        else:
            tracker.log(f"Skipping IDM (start_phase={config.start_phase})")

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
