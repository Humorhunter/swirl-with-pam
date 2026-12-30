#!/usr/bin/env python3
"""
Build SFT data from the canonical trajectory datasets.

This script deliberately reads only the requested splits (default:
train and val). Test splits are never loaded here; they are reserved for
final evaluation.

Task-specific targets:

  FDM: prompt -> future_image_ids (N frames, each followed by <eoi>) + <eos>
  IDM: prompt -> future action ids + <eos>
  PAM: prompt -> future action ids + <eos>

The old implementation used ``action_ids`` as FDM labels. That trained an
action predictor, not an image generator; this script fails loudly instead
of silently doing that.

Outputs:

  tokenized/trajectory_sft/{split}/hf_dataset          combined, task column
  tokenized/trajectory_sft_{task}/{split}/hf_dataset   task-specific

Usage:
  python scripts/build_sft_data.py --dataset_root $DATA \
      --tokenizer_path <model> --tasks fdm idm pam
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from experiment_pipeline.common import ensure_writable_output_root

PROMPT_KEYS = {
    "fdm": "fdp_prompt_ids",
    "idm": "idp_prompt_ids",
    "pam": "pam_prompt_ids",
}
TASK_DIRS = {
    "fdm": "trajectory_fdm",
    "idm": "trajectory_idm",
    "pam": "trajectory_pam",
}


def _as_list(value: Any) -> List[int]:
    if value is None:
        return []
    if isinstance(value, list):
        return [int(x) for x in value]
    return [int(x) for x in value.tolist()]


def _append_eos(target: List[int], eos_id: int) -> List[int]:
    if target and target[-1] == eos_id:
        return target
    return target + [eos_id]


def convert_sample(
    sample: Dict[str, Any],
    task: str,
    tokenizer,
    eos_id: int,
) -> Optional[Dict[str, Any]]:
    """Convert one canonical trajectory sample to SFT format."""
    prompt_key = PROMPT_KEYS[task]
    prompt_ids = _as_list(sample.get(prompt_key))
    if not prompt_ids:
        return None

    if task == "fdm":
        target_ids = _as_list(sample.get("future_image_ids"))
        if not target_ids:
            # A FDM sample without image targets cannot be used for image SFT.
            return None
    else:
        target_value = sample.get("future_action_ids")
        if target_value is None or len(target_value) == 0:
            target_value = sample.get("action_ids")
        target_ids = _as_list(target_value)
        if not target_ids:
            return None

    target_ids = _append_eos(target_ids, eos_id)
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "task": task,
        "transition_id": sample.get("transition_id", ""),
        "run_id": sample.get("run_id", ""),
    }


def _dataset_path(root: Path, task: str, split: str) -> Path:
    return root / "tokenized" / TASK_DIRS[task] / split / "hf_dataset"


def _load_task_split(
    root: Path,
    task: str,
    split: str,
    tokenizer,
    eos_id: int,
    max_samples: Optional[int],
    skips: Counter,
) -> List[Dict[str, Any]]:
    path = _dataset_path(root, task, split)
    if not path.exists():
        print(f"[WARN] missing {task}/{split}: {path}")
        return []

    ds = load_from_disk(str(path))
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    records: List[Dict[str, Any]] = []
    for sample in ds:
        converted = convert_sample(sample, task, tokenizer, eos_id)
        if converted is None:
            skips[f"{task}:missing_target"] += 1
            continue
        records.append(converted)
    print(f"  {task}/{split}: {len(records)} SFT samples")
    return records


def _save(records: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    if not records:
        print(f"[WARN] no records for {out_dir}, not writing")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(list(records)).save_to_disk(str(out_dir))
    print(f"  saved {len(records)} -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build task-correct SFT data")
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=str(REPO_ROOT / "models" / "Gemma_2B_Liquid"),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(PROMPT_KEYS),
        default=["fdm", "idm", "pam"],
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val", "id_test", "ood_test"],
        help="Only train/val are allowed by default; do not add tests here.",
    )
    parser.add_argument("--max_samples_per_split", type=int, default=None)
    parser.add_argument(
        "--output_root",
        type=Path,
        default=None,
        help="Writable root for SFT outputs and done markers; canonical data are read from --dataset_root",
    )
    args = parser.parse_args()
    output_root = ensure_writable_output_root(args.output_root or args.dataset_root)

    leaked = set(args.splits) & {"id_test", "ood_test"}
    if leaked:
        raise ValueError(
            f"refusing to build SFT data from test splits: {sorted(leaked)}"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    eos_id = tokenizer.eos_token_id

    tokenized_root = output_root / "tokenized"
    skips: Counter = Counter()
    by_split: Dict[str, List[Dict[str, Any]]] = {split: [] for split in args.splits}
    task_counts: Dict[str, Dict[str, int]] = {
        task: {split: 0 for split in args.splits} for task in args.tasks
    }
    max_sequence_lengths: Dict[str, Dict[str, int]] = {
        task: {split: 0 for split in args.splits} for task in args.tasks
    }

    for split in args.splits:
        for task in args.tasks:
            records = _load_task_split(
                args.dataset_root,
                task,
                split,
                tokenizer,
                eos_id,
                args.max_samples_per_split,
                skips,
            )
            by_split[split].extend(records)
            task_counts[task][split] = len(records)
            max_sequence_lengths[task][split] = max(
                (len(record["input_ids"]) for record in records), default=0
            )

            # Save task-specific dataset for task-specific model initialization.
            _save(
                records,
                tokenized_root
                / f"trajectory_sft_{task}"
                / split
                / "hf_dataset",
            )

    for split, records in by_split.items():
        _save(
            records,
            tokenized_root / "trajectory_sft" / split / "hf_dataset",
        )

    done = {
        "builder_version": "2026-12-22-v1",
        "source_dataset_root": str(args.dataset_root.resolve()),
        "output_root": str(output_root.resolve()),
        "tasks": list(args.tasks),
        "splits": list(args.splits),
        "task_counts": task_counts,
        "combined_counts": {
            split: len(records) for split, records in by_split.items()
        },
        "max_sequence_lengths": max_sequence_lengths,
        "skips": dict(skips),
        "max_samples_per_split": args.max_samples_per_split,
    }
    tokenized_root.mkdir(parents=True, exist_ok=True)
    with open(tokenized_root / "sft.done.json", "w", encoding="utf-8") as f:
        json.dump(done, f, indent=2, ensure_ascii=False)

    print(f"\nSFT build skips: {dict(skips)}")
    print(f"Done marker: {tokenized_root / 'sft.done.json'}")


if __name__ == "__main__":
    main()
