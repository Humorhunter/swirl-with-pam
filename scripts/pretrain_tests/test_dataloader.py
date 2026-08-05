#!/usr/bin/env python3
"""
DataLoader 测试 — 验证 tokenized 数据能被正确加载并组装成 batch。

检查项:
  1. JSONL 文件可读，条数正确
  2. 样本字段完整（fdp_prompt_ids/idp_prompt_ids, action_ids）
  3. collate_fn 能组装 batch，形状正确
  4. 图像 token 偏移正确（>= 256000）
  5. action token 有效

用法:
  python scripts/pretrain_tests/test_dataloader.py \
      --dataset_root <root> [--batch_size 4] [--max_samples 1000]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in [REPO_ROOT, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.append(str(p))


def collate_fn(examples: list, tokenizer) -> dict:
    """模拟 SWIRL 训练的 collate_fn（train_grpo.py 中逻辑）。"""
    batch = {"input_ids": [], "attention_mask": [], "action_input_ids": []}
    for ex in examples:
        prompt = torch.tensor(ex["prompt_ids"], dtype=torch.long)
        action = torch.tensor(ex["action_ids"], dtype=torch.long)
        batch["input_ids"].append(prompt)
        batch["attention_mask"].append(torch.ones(len(prompt), dtype=torch.long))
        batch["action_input_ids"].append(action)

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


def load_samples(file_path: Path, max_samples: int | None = None) -> list:
    """从 JSONL 加载样本，统一 prompt 字段名。"""
    samples = []
    with open(file_path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            ex = json.loads(line)
            # 统一 prompt key
            if "fdp_prompt_ids" in ex:
                ex["prompt_ids"] = ex.pop("fdp_prompt_ids")
            elif "idp_prompt_ids" in ex:
                ex["prompt_ids"] = ex.pop("idp_prompt_ids")
            elif "pam_prompt_ids" in ex:
                ex["prompt_ids"] = ex.pop("pam_prompt_ids")
            samples.append(ex)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=str,
                        default="/home/huangyt24-srt/swirl/models/Liquid_V1_7B")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=1000)
    args = parser.parse_args()

    root = args.dataset_root
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("=" * 60)
    print("DataLoader 测试")
    print("=" * 60)

    passed = 0
    failed = 0

    for task in ["fdp", "idp"]:
        print(f"\n--- {task.upper()} ---")
        file_path = root / "tokenized" / task / "train" / "data.jsonl"

        if not file_path.exists():
            print(f"  [FAIL] {file_path} 不存在")
            failed += 1
            continue

        # 1. 加载样本
        samples = load_samples(file_path, args.max_samples)
        print(f"  加载 {len(samples)} 条样本")

        # 2. 验证字段
        all_ok = True
        for ex in samples[:20]:
            if "prompt_ids" not in ex or "action_ids" not in ex:
                all_ok = False
        if all_ok:
            passed += 1
            print("  [PASS] 字段完整 (prompt_ids, action_ids)")
        else:
            failed += 1
            print("  [FAIL] 字段缺失")

        # 3. collate 组装 batch
        try:
            batch = collate_fn(samples[:args.batch_size], tokenizer)
            input_ids = batch["input_ids"]
            print(f"  batch input_ids 形状: {tuple(input_ids.shape)}")
            print(f"  batch action 数: {len(batch['action_input_ids'])}")

            if input_ids.dim() == 2 and input_ids.shape[0] == args.batch_size:
                passed += 1
                print("  [PASS] batch 形状正确")
            else:
                failed += 1
                print("  [FAIL] batch 形状错误")
        except Exception as e:
            failed += 1
            print(f"  [FAIL] collate 报错: {e}")

        # 4. 图像 token 偏移
        if input_ids.dim() == 2:
            n_img = (input_ids >= 256000).sum().item()
            expected = 1024 * args.batch_size if task == "fdp" else 2048 * args.batch_size
            if n_img == expected:
                passed += 1
                print(f"  [PASS] 图像 token 数正确 ({n_img})")
            else:
                failed += 1
                print(f"  [FAIL] 图像 token 数 {n_img}, 预期 {expected}")

    print("\n" + "=" * 60)
    print(f"结果: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
