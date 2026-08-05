#!/usr/bin/env python3
"""
小样本过拟合测试 — 验证 SWIRL 适配代码能正常训练。

流程:
  1. 从 tokenized/fdp 取少量样本
  2. 为每个样本构造完整序列: prompt + 目标图像 token + <eoi> + <eos>
     labels: 只监督目标图像部分（-100 屏蔽 prompt）
  3. 用标准 next-token loss 训练少量步
  4. 验证 loss 显著下降（过拟合到接近 0）

用法:
  python scripts/pretrain_tests/test_overfit.py \
      --dataset_root <root> [--device cuda:0] [--num_samples 16] [--steps 20]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in [REPO_ROOT, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.append(str(p))


def build_sequence(tokenizer, prompt_ids: list, target_vq: torch.Tensor, device: str) -> tuple:
    """
    构造完整训练序列:
      full = [prompt_ids, target_vq, <eoi>, <eos>]
      labels = [-100 × len(prompt), target_vq, <eoi>, <eos>]
    """
    eoi = torch.tensor(tokenizer.encode('<eoi>', add_special_tokens=False), dtype=torch.long)
    eos = torch.tensor([tokenizer.eos_token_id], dtype=torch.long)

    prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
    full = torch.cat([prompt_t, target_vq, eoi, eos]).to(device)
    labels = torch.full_like(full, -100)
    labels[len(prompt_t):] = full[len(prompt_t):]
    return full, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=str,
                        default="/home/huangyt24-srt/swirl/models/Liquid_V1_7B")
    parser.add_argument("--vq_root", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = args.dataset_root
    vq_root = args.vq_root or root / "vq_tokens"

    print(f"Device: {args.device}")
    print(f"是否可用 CUDA: {torch.cuda.is_available()}")

    # ---- 加载 tokenizer 和模型 ----
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"加载模型: {args.tokenizer_path}")
    # flash_attn: GLIBC 不兼容；sdpa: vmap 掩码创建 OOM；用 eager（内存最稳）
    model = AutoModelForCausalLM.from_pretrained(
        args.tokenizer_path,
        torch_dtype=torch.bfloat16,
        attn_implementation='eager',
        use_cache=False,
        low_cpu_mem_usage=True,
        device_map=args.device,
    )
    model.gradient_checkpointing_enable()  # 省激活显存
    model.train()
    print(f"模型参数: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    print(f"GPU 已用显存: {torch.cuda.memory_allocated(0)/1e9:.1f} GB")

    # ---- 加载少量样本 ----
    fdp_file = root / "tokenized" / "fdp" / "train" / "data.jsonl"
    samples = []
    with open(fdp_file) as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= args.num_samples:
                break

    # 构建完整序列（需要从 vq_tokens 加载目标图）
    print(f"构建 {len(samples)} 个完整序列...")
    sequences = []
    for ex in samples:
        tid = ex["transition_id"]
        run_id = tid.split("__")[0]
        step = int(tid.split("t")[-1])
        # transition step s → frame_from = s*15, frame_to = (s+1)*15
        frame_to = (step + 1) * 15
        vq_to = torch.load(vq_root / "dominoes" / run_id / f"{frame_to:04d}.pt", map_location='cpu')
        full, labels = build_sequence(tokenizer, ex["fdp_prompt_ids"], vq_to, args.device)
        sequences.append((full, labels))

    # 打乱
    random.shuffle(sequences)

    # ---- 训练循环 ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"\n开始过拟合训练: {args.steps} 步, {args.num_samples} 样本, lr={args.lr}")
    print(f"{'Step':>4} {'Loss':>10}")

    losses = []
    for step in range(args.steps):
        total_loss = 0.0
        for full, labels in sequences:
            optimizer.zero_grad()
            outputs = model(input_ids=full, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(sequences)
        losses.append(avg)
        print(f"{step:4d} {avg:10.4f}")

    # ---- 判定 ----
    first, last = losses[0], losses[-1]
    print(f"\n初始 loss: {first:.4f}, 最终 loss: {last:.4f}")
    reduction = (first - last) / first

    if reduction > 0.5:
        print(f"[PASS] Loss 显著下降 ({reduction:.1%}), 过拟合正常")
        sys.exit(0)
    else:
        print(f"[FAIL] Loss 下降不足 ({reduction:.1%}), 可能存在 bug")
        sys.exit(1)


if __name__ == "__main__":
    main()
