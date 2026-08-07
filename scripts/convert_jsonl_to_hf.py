#!/usr/bin/env python3
"""
jsonl → HuggingFace Dataset 转换脚本（学生C/黄元涛）。

train_grpo.py 用 load_from_disk() 加载 HF Dataset（arrow 格式），
而我们 tokenized/ 存的是 jsonl。此脚本做一次性转换。

输入: tokenized/{fdp,idp}/{split}/data.jsonl
输出: tokenized/{fdp,idp}/{split}/hf_dataset/  (save_to_disk 格式)

用法:
  python scripts/convert_jsonl_to_hf.py \
      --dataset_root <root> [--tasks fdp idp] [--splits train val id_test ood_test]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))


def convert_file(in_file: Path, out_dir: Path):
    """单个 jsonl → HF Dataset（save_to_disk）。"""
    samples = []
    with open(in_file) as f:
        for line in f:
            ex = json.loads(line)
            # 转成 numpy 数组（HF Dataset 存储友好）
            new_ex = {}
            for k, v in ex.items():
                if isinstance(v, list):
                    new_ex[k] = np.array(v, dtype=np.int64)
                else:
                    new_ex[k] = v
            samples.append(new_ex)

    ds = Dataset.from_list(samples)
    ds.save_to_disk(str(out_dir))
    print(f"  {in_file.name}: {len(ds)} samples → {out_dir}")
    return len(ds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["fdp", "idp"])
    parser.add_argument("--splits", nargs="+", default=["train", "val", "id_test", "ood_test"])
    args = parser.parse_args()

    root = args.dataset_root
    total = 0

    for task in args.tasks:
        print(f"\n=== {task.upper()} ===")
        for split in args.splits:
            in_file = root / "tokenized" / task / split / "data.jsonl"
            if not in_file.exists():
                print(f"  [skip] {in_file} 不存在")
                continue
            out_dir = root / "tokenized" / task / split / "hf_dataset"
            n = convert_file(in_file, out_dir)
            total += n

    print(f"\n✅ 转换完成，共 {total} 条样本")
    print("训练入口用法:")
    print("  FDP: python src/grpo/train_grpo.py --dataset_paths <root>/tokenized/fdp/train/hf_dataset ...")
    print("  IDP: python src/grpo_idp/train_grpo.py --dataset_paths <root>/tokenized/idp/train/hf_dataset ...")


if __name__ == "__main__":
    main()
