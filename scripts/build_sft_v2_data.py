#!/usr/bin/env python3
"""
构建 SFT v2 数据: 在 v1 基础上，FDM 样本增加 ground truth 图像 VQ token 作为 labels。

v1: prompt_ids + action_ids + eos → labels 只对 action 部分
v2: prompt_ids + gen_vq_tokens + eos → labels 对 gen_vq 部分（2048 tokens）

用法:
  python scripts/build_sft_v2_data.py --dataset_root $DATA
"""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

import torch
from datasets import load_from_disk, Dataset, concatenate_datasets
from transformers import AutoTokenizer
from tqdm import tqdm


def get_vq_frames(run_id, start_step, context=3, gen=2, vq_root=None, trans_map=None):
    """Get gen frame VQ tokens for a window."""
    frame_numbers = []
    for i in range(context, context + gen):
        tid = f"{run_id}__t{i:02d}"
        if tid in trans_map:
            frame_numbers.append(trans_map[tid]["frame_from"])
        else:
            return None, None

    vq_tokens = []
    for fnum in frame_numbers:
        path = vq_root / run_id / f"{fnum:04d}.pt"
        if not path.exists():
            return None, None
        vq_tokens.append(torch.load(path, map_location="cpu"))

    return frame_numbers, vq_tokens


def build_fdm_sft_v2(fdp_prompt_ids, gen_vq_list, eoi_id, eos_id, boi_id):
    """Build FDM SFT v2 sequence with ground truth VQ tokens as labels."""
    gen_part = []
    for i, vq in enumerate(gen_vq_list):
        if i > 0:
            gen_part.append(boi_id)
        gen_part.extend(vq.tolist())
        gen_part.append(eoi_id)
    gen_part.append(eos_id)

    full_ids = list(fdp_prompt_ids) + gen_part
    labels = [-100] * len(fdp_prompt_ids) + gen_part
    attention_mask = [1] * len(full_ids)

    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--model_path", type=str,
                        default="/villa/huangyt24-srt/swirl/models/Gemma_2B_Liquid")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples for quick test")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    tokenized_root = dataset_root / "tokenized"
    vq_root = dataset_root / "vq_tokens" / "dominoes"

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    boi_id = tokenizer.convert_tokens_to_ids("<boi>")
    eoi_id = tokenizer.convert_tokens_to_ids("<eoi>")
    eos_id = tokenizer.eos_token_id
    print(f"[INFO] token IDs: boi={boi_id}, eoi={eoi_id}, eos={eos_id}")

    # Load transitions for frame mapping
    trans_file = dataset_root / "transitions" / "count" / "transitions.jsonl"
    trans_map = {}
    print(f"[INFO] Loading transitions from {trans_file}")
    with open(trans_file) as f:
        for line in f:
            t = json.loads(line)
            trans_map[t["transition_id"]] = t
    print(f"[INFO] Loaded {len(trans_map)} transitions")

    # Build FDM v2 (with VQ token labels)
    fdm_records = []
    fdm_skipped = 0
    context, gen = 3, 2

    for split in ["train", "val", "id_test", "ood_test"]:
        ds_path = tokenized_root / "trajectory_fdm" / split / "hf_dataset"
        if not ds_path.exists():
            print(f"[WARN] {ds_path} not found")
            continue

        print(f"  Processing FDM {split} ...")
        ds = load_from_disk(str(ds_path))
        if args.max_samples and len(ds) > args.max_samples:
            ds = ds.select(range(args.max_samples))

        for ex in tqdm(ds, desc=f"FDM {split}"):
            tid = ex["transition_id"]
            parts = tid.split("__")
            if len(parts) != 2:
                fdm_skipped += 1
                continue
            run_id = parts[0]
            try:
                start_step = int(parts[1][1:])
            except ValueError:
                fdm_skipped += 1
                continue

            frame_nums, gen_vq = get_vq_frames(
                run_id, start_step, context, gen, vq_root, trans_map
            )
            if gen_vq is None:
                fdm_skipped += 1
                continue

            rec = build_fdm_sft_v2(
                ex["fdp_prompt_ids"], gen_vq, eoi_id, eos_id, boi_id
            )
            fdm_records.append(rec)

    print(f"[INFO] FDM v2: {len(fdm_records)} records, skipped {fdm_skipped}")

    # Build IDM (same as v1: prompt + action)
    # Build PAM (same as v1: prompt + action)
    # Use the existing build_sft_data.py logic for IDM/PAM
    idm_records = []
    pam_records = []

    for task, label_key in [("trajectory_idm", "idp_prompt_ids"),
                            ("trajectory_pam", "pam_prompt_ids")]:
        for split in ["train", "val", "id_test", "ood_test"]:
            ds_path = tokenized_root / task / split / "hf_dataset"
            if not ds_path.exists():
                continue
            print(f"  Processing {task} {split} ...")
            ds = load_from_disk(str(ds_path))
            if args.max_samples and len(ds) > args.max_samples:
                ds = ds.select(range(args.max_samples))

            for ex in tqdm(ds, desc=f"{task} {split}"):
                prompt_ids = ex[label_key]
                action_ids = ex.get("action_ids", [])
                full_ids = list(prompt_ids) + list(action_ids) + [eos_id]
                labels = [-100] * len(prompt_ids) + list(action_ids) + [eos_id]
                attention_mask = [1] * len(full_ids)

                rec = {
                    "input_ids": full_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                }
                if task == "trajectory_idm":
                    idm_records.append(rec)
                else:
                    pam_records.append(rec)

    print(f"[INFO] IDM: {len(idm_records)} records")
    print(f"[INFO] PAM: {len(pam_records)} records")

    # Duplicate FDM records to increase VQ token learning signal
    FDM_RATIO = 5
    fdm_records = fdm_records * FDM_RATIO
    print(f"[INFO] FDM ratio: {FDM_RATIO}x, effective FDM: {len(fdm_records)} records")

    # Combine all
    all_records = fdm_records + idm_records + pam_records
    total_fdm = len(fdm_records)
    print(f"[INFO] Total: {len(all_records)} records (FDM {total_fdm}/{len(all_records)} = {100*total_fdm/len(all_records):.0f}%)")

    full_sft = Dataset.from_list(all_records).shuffle(seed=42)
    output_dir = tokenized_root / "trajectory_sft_v3"
    output_dir.mkdir(parents=True, exist_ok=True)
    full_sft.save_to_disk(str(output_dir))
    print(f"[INFO] Saved to {output_dir}")

    # Verify
    ds_check = load_from_disk(str(output_dir))
    sample = ds_check[0]
    n_labels = sum(1 for l in sample["labels"] if l != -100)
    print(f"[VERIFY] {len(ds_check)} samples, sample 0: input_len={len(sample['input_ids'])}, "
          f"labels_non_neg100={n_labels}")


if __name__ == "__main__":
    main()