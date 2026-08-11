#!/usr/bin/env python3
"""
将轨迹 GRPO 数据 (FDM/IDM/PAM) 转换成 SFT 格式 (input_ids + labels + attention_mask)。

SFT 格式: prompt_ids + action_ids + [eos]
          labels 对 prompt 部分设为 -100，仅监督 action 部分。

用法:
  python scripts/build_sft_data.py --dataset_root $DATA
"""
import argparse
import json
import os
from pathlib import Path

from datasets import load_from_disk, Dataset, concatenate_datasets
from transformers import AutoTokenizer


def convert_split(dataset, tokenizer, split_name, model_path):
    """将一个 HF Dataset (必须有 xxx_prompt_ids + action_ids 列) 转为 SFT 格式。"""
    eos_id = tokenizer.eos_token_id
    records = []

    for ex in dataset:
        # 找 prompt_ids 列（可能是 fdp_prompt_ids / idp_prompt_ids / pam_prompt_ids）
        prompt_key = None
        for key in ex:
            if key.endswith("_prompt_ids"):
                prompt_key = key
                break
        if prompt_key is None:
            print(f"[WARN] No prompt_ids column in sample {ex.get('transition_id', '?')}, skipping")
            continue

        prompt_ids = ex[prompt_key]
        action_ids = ex.get("action_ids", [])

        full_ids = list(prompt_ids) + list(action_ids) + [eos_id]
        labels = [-100] * len(prompt_ids) + list(action_ids) + [eos_id]
        attention_mask = [1] * len(full_ids)

        records.append({
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        })

    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser(description="Build SFT data from trajectory datasets")
    parser.add_argument("--dataset_root", type=str, required=True,
                        help="Root of tokenized datasets (e.g., $DATA)")
    parser.add_argument("--model_path", type=str,
                        default="/villa/huangyt24-srt/swirl/models/Gemma_2B_Liquid",
                        help="Path to model/tokenizer")
    parser.add_argument("--max_samples_per_split", type=int, default=None,
                        help="Limit samples per split for quick test")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root) / "tokenized"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    eos_id = tokenizer.eos_token_id
    print(f"[INFO] Tokenizer loaded, eos_token_id={eos_id}")

    # 收集 FDM + IDM 所有 split 的数据
    all_datasets = []
    for task in ["trajectory_fdm", "trajectory_idm"]:
        task_dir = dataset_root / task
        if not task_dir.exists():
            print(f"[WARN] {task_dir} not found, skipping")
            continue

        for split in ["train", "val", "id_test", "ood_test"]:
            ds_path = task_dir / split / "hf_dataset"
            if not ds_path.exists():
                print(f"[WARN] {ds_path} not found, skipping")
                continue

            print(f"  Loading {task}/{split} ...")
            ds = load_from_disk(str(ds_path))
            if args.max_samples_per_split and len(ds) > args.max_samples_per_split:
                ds = ds.select(range(args.max_samples_per_split))

            ds_sft = convert_split(ds, tokenizer, split, args.model_path)
            all_datasets.append(ds_sft)
            print(f"    -> {len(ds_sft)} SFT samples")

    if not all_datasets:
        print("[ERROR] No datasets found!")
        return

    full_sft = concatenate_datasets(all_datasets).shuffle(seed=42)
    print(f"\n[INFO] Total SFT samples: {len(full_sft)}")

    output_dir = dataset_root / "trajectory_sft"
    output_dir.mkdir(parents=True, exist_ok=True)
    full_sft.save_to_disk(str(output_dir))
    print(f"[INFO] Saved to {output_dir}")

    # 验证
    ds_check = load_from_disk(str(output_dir))  
    sample = ds_check[0]
    print(f"\n[VERIFY] Columns: {ds_check.column_names}")
    print(f"[VERIFY] Sample 0: input_ids len={len(sample['input_ids'])}, "
          f"labels non-(-100) count={sum(1 for l in sample['labels'] if l != -100)}, "
          f"first 5 prompt={sample['input_ids'][:5]}")


if __name__ == "__main__":
    main()
