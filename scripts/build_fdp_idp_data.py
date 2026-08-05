#!/usr/bin/env python3
"""
FDP/IDP tokenized 数据构建脚本（学生C/黄元涛）。

输入:
  transitions/count/transitions.jsonl    Student B: 帧对 + split（action=null）
  vq_tokens/actions_index.jsonl          Student C: transition_id → action（已生成）
  vq_tokens/dominoes/{run}/{frame}.pt    Student C: 预编码的 VQ tokens
  models/Liquid_V1_7B                     tokenizer（文本词表）

输出（tokenized/ 目录）:
  fdp/{split}/{shard}.jsonl     FDP 训练数据: fdp_prompt_ids + action_ids
  idp/{split}/{shard}.jsonl     IDP 训练数据: idp_prompt_ids + action_ids

FDP prompt 格式（对齐 SWIRL 原实现）:
  <boi>O_t<eoi>\n{instruction} {action}<boi>    → 生成 O_{t+1}
IDP prompt 格式（对齐 SWIRL 原实现）:
  <boi>O_t<eoi><boi>O_{t+1}<eoi>\n{instruction}  → 生成 {action}

关键: 直接读取预编码 VQ token，不重新跑 VQ 模型。
"""

import argparse
import json
import sys
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in [REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "vision_tokenizers" / "chameleon"]:
    if str(p) not in sys.path:
        sys.path.append(str(p))

from utils import tokenizer_image_token, LIQUID_IMAGE_TOKEN_INDEX

# 图像 token 词表偏移（与 VQ 编码时一致）
IMAGE_VOCAB_OFFSET = 256000


def sample_fdp_instructions():
    """与 SWIRL 原实现一致的指令集。"""
    return random.choice([
        "Modify the provided image based on the given instruction:",
        "Make changes to the image following the instruction:",
        "Alter the given image as described in the instruction:",
        "Update the image according to the specified instruction:",
        "Transform the provided image following the instruction:",
        "Apply the instruction to edit the given image:",
        "Adjust the image based on the provided instruction:",
        "Carry out the edits on the image as instructed:",
        "Revise the given image according to the instruction:",
        "Follow the instruction to modify the provided image:",
    ])


def sample_idp_instructions():
    """与 SWIRL 原实现一致的 IDP 指令集。"""
    return random.choice([
        "Given two consecutive images, identify and briefly describe the action that most likely caused the change from the first to the second. Use clear, concise natural language to explain the state transition.",
        "You will receive a pair of sequential images. Your goal is to infer the action that occurred between them and summarize it in a short, natural language description highlighting the key change.",
        "Observe the two provided images in order. Determine the most probable action that led from the first image to the second, and describe it clearly and succinctly in natural language.",
        "Given two consecutive visual observations, infer what action took place between them. Express this action in a concise natural language description capturing the essential change.",
    ])


def build_fdp_sample(tokenizer, vq_tokens: torch.Tensor, action_text: str) -> dict:
    """
    构建 FDP 样本:
      prompt = <boi>O_t<eoi>\n{instruction} {action}<boi>
      target = O_{t+1}（不在 prompt 中，训练时由模型生成）
    """
    instruction = sample_fdp_instructions()
    text_prompt = f'<boi><image><eoi>\n{instruction} {action_text}<boi>'

    text_ids = tokenizer_image_token(
        text_prompt, tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt'
    )

    img_idx = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
    if img_idx.numel() == 0:
        return None
    img_idx = img_idx[0].item()

    prompt_ids = torch.cat([
        text_ids[:img_idx],
        vq_tokens,
        text_ids[img_idx + 1:]
    ], dim=0)

    action_ids = tokenizer.encode(action_text, add_special_tokens=False)

    return {
        "fdp_prompt_ids": prompt_ids.numpy().tolist(),
        "action_ids": list(action_ids),
        "raw_action": action_text,
    }


def build_idp_sample(tokenizer, vq_tokens_from: torch.Tensor, vq_tokens_to: torch.Tensor,
                    action_text: str) -> dict:
    """
    构建 IDP 样本:
      prompt = <boi>O_t<eoi><boi>O_{t+1}<eoi>\n{instruction}
      target = {action}
    """
    instruction = sample_idp_instructions()
    text_prompt = f'<boi><image><eoi><boi><image><eoi>\n{instruction}'

    text_ids = tokenizer_image_token(
        text_prompt, tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt'
    )

    img_indices = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
    if img_indices.numel() != 2:
        return None

    # 交替拼接: 文本段, O_t, 文本段, O_{t+1}, 文本段
    i0, i1 = img_indices[0].item(), img_indices[1].item()
    prompt_ids = torch.cat([
        text_ids[:i0],
        vq_tokens_from,
        text_ids[i0 + 1:i1],
        vq_tokens_to,
        text_ids[i1 + 1:],
    ], dim=0)

    action_ids = tokenizer.encode(action_text, add_special_tokens=False)

    return {
        "idp_prompt_ids": prompt_ids.numpy().tolist(),
        "action_ids": list(action_ids),
        "raw_action": action_text,
    }


def main():
    parser = argparse.ArgumentParser(description="Build FDP/IDP tokenized data")
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=str,
                        default="/home/huangyt24-srt/swirl/models/Liquid_V1_7B")
    parser.add_argument("--transitions_file", type=Path, default=None)
    parser.add_argument("--actions_file", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="tokenized/ output dir (default: <dataset_root>/tokenized)")
    parser.add_argument("--vq_root", type=Path, default=None,
                        help="vq_tokens dir (default: <dataset_root>/vq_tokens)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process first N transitions (testing)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    dataset_root = args.dataset_root
    vq_root = args.vq_root or dataset_root / "vq_tokens"
    transitions_file = args.transitions_file or dataset_root / "transitions" / "count" / "transitions.jsonl"
    actions_file = args.actions_file or vq_root / "actions_index.jsonl"
    out_dir = args.out_dir or dataset_root / "tokenized"

    # ---- 加载 tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side='left')
    print(f"Tokenizer loaded: vocab={len(tokenizer)}")

    # ---- 加载 actions 索引 ----
    actions_map = {}
    with open(actions_file) as f:
        for line in f:
            r = json.loads(line)
            actions_map[r["transition_id"]] = r["action"]
    print(f"Loaded {len(actions_map)} actions")

    # ---- 读取 transitions ----
    transitions = []
    with open(transitions_file) as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            transitions.append(json.loads(line))
    print(f"Loaded {len(transitions)} transitions")

    # ---- 构建样本 ----
    fdp_samples = []
    idp_samples = []
    skipped = 0

    for t in transitions:
        tid = t["transition_id"]
        run_id = t["run_id"]
        f0, f1 = t["frame_from"], t["frame_to"]
        action_text = actions_map.get(tid)

        if not action_text:
            skipped += 1
            continue

        # 加载 VQ tokens（帧号补零对齐）
        vq_from_path = vq_root / "dominoes" / run_id / f"{f0:04d}.pt"
        vq_to_path = vq_root / "dominoes" / run_id / f"{f1:04d}.pt"

        if not vq_from_path.exists() or not vq_to_path.exists():
            skipped += 1
            continue

        vq_from = torch.load(vq_from_path, map_location='cpu')
        vq_to = torch.load(vq_to_path, map_location='cpu')

        fdp = build_fdp_sample(tokenizer, vq_from, action_text)
        idp = build_idp_sample(tokenizer, vq_from, vq_to, action_text)

        if fdp:
            fdp["transition_id"] = tid
            fdp["split"] = t["split"]
            fdp_samples.append(fdp)
        if idp:
            idp["transition_id"] = tid
            idp["split"] = t["split"]
            idp_samples.append(idp)

        if not fdp or not idp:
            skipped += 1

    print(f"Built {len(fdp_samples)} FDP, {len(idp_samples)} IDP samples, skipped {skipped}")

    # ---- 按 split 写入 ----
    for task, samples in [("fdp", fdp_samples), ("idp", idp_samples)]:
        for split in ["train", "val", "id_test", "ood_test"]:
            split_samples = [s for s in samples if s["split"] == split]
            split_dir = out_dir / task / split
            split_dir.mkdir(parents=True, exist_ok=True)

            out_file = split_dir / "data.jsonl"
            with open(out_file, "w") as f:
                for s in split_samples:
                    # 去掉 split 字段，与 SWIRL collate 兼容
                    s_out = {k: v for k, v in s.items() if k != "split"}
                    f.write(json.dumps(s_out) + "\n")
            print(f"  {task}/{split}: {len(split_samples)} samples → {out_file}")

    # ---- 写 done 文件 ----
    done = {
        "task": "FDP/IDP tokenized 数据构建 (学生C/黄元涛)",
        "input": {
            "transitions": str(transitions_file.relative_to(dataset_root)),
            "actions": str(actions_file.relative_to(dataset_root)),
            "vq_tokens": str(vq_root.relative_to(dataset_root)),
        },
        "fdp_total": len(fdp_samples),
        "idp_total": len(idp_samples),
        "skipped": skipped,
        "completed_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    with open(out_dir / "tokenized.done.json", "w") as f:
        json.dump(done, f, indent=2, ensure_ascii=False)

    # ---- 打印样例 ----
    if fdp_samples:
        s = fdp_samples[0]
        print(f"\nFDP 样例: {s['transition_id']}")
        print(f"  prompt_ids 长度: {len(s['fdp_prompt_ids'])}")
        print(f"  action: {s['raw_action'][:100]}...")


if __name__ == "__main__":
    main()
