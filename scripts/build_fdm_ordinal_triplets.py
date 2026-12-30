#!/usr/bin/env python3
"""Build true/perturb_1/perturb_2 FDM ordinal triplets from the train split only.

Each eligible training window yields three ordered rows sharing one sliding
window and one ground-truth future:
  0: true plan
  1: perturb_1 (last future action replaced by canonical schema-valid static JSON)
  2: perturb_2 (last two future actions replaced by canonical static JSON)
The canonical validation and test splits are never read here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from datasets import Dataset, Features, Sequence as HFSequence, Value, load_from_disk
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data.split_guard import assert_not_test_split_path
from data.trajectory_prompts import build_fdm_prompt
from evaluation.trajectory.plan_controls import (
    STATIC_NOOP_ACTION,
    is_schema_valid_action,
)

GROUP_ROLES = ("true", "perturb_1", "perturb_2")


def _append_eos(target: List[int], eos_id: int) -> List[int]:
    return target + [eos_id]


def build_triplets(
    dataset_path: Path,
    output_dir: Path,
    tokenizer_path: str,
    *,
    world_size_divisor: int = 8,
    max_length: int = 8192,
) -> Dict[str, Any]:
    assert_not_test_split_path(str(dataset_path))
    dataset = load_from_disk(str(dataset_path))
    if any(str(split) != "train" for split in dataset["split"]):
        raise ValueError("ordinal triplet builder accepts train split only")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    eos_id = int(tokenizer.eos_token_id)
    divisor = max(1, int(world_size_divisor))

    eligible: List[Dict[str, Any]] = []
    dropped_ineligible = 0
    for sample in dataset:
        future = [str(action) for action in sample["future_actions"]]
        if (
            len(future) < 2
            or not all(is_schema_valid_action(action) for action in future)
            or any(action == STATIC_NOOP_ACTION for action in future)
        ):
            dropped_ineligible += 1
            continue
        eligible.append(sample)
    dropped_tail = len(eligible) % divisor
    if dropped_tail:
        eligible = eligible[: len(eligible) - dropped_tail]
    if not eligible:
        raise ValueError("no eligible source samples for ordinal triplets")

    features = Features(
        {
            "group_id": Value("int32"),
            "group_role": Value("int8"),
            "control": Value("string"),
            "transition_id": Value("string"),
            "input_ids": HFSequence(Value("int32")),
            "labels": HFSequence(Value("int32")),
        }
    )
    counts: Counter = Counter()
    max_seen = 0

    def rows():
        nonlocal max_seen
        for group_id, sample in enumerate(eligible):
            future = [str(action) for action in sample["future_actions"]]
            past = [str(action) for action in sample["past_actions"]]
            transition_id = str(sample["transition_id"])
            try:
                true_prompt = [int(x) for x in sample["fdp_prompt_ids"]]
            except Exception:
                frames = torch.tensor(sample["frame_image_ids"], dtype=torch.long)
                num_past = int(sample["num_past_frames"])
                past_vq = [frames[i] for i in range(num_past)]
                prompt = build_fdm_prompt(tokenizer, past_vq, past, future)
                if prompt is None:
                    raise ValueError(f"failed to build true prompt for {transition_id}")
                true_prompt = [int(x) for x in prompt.tolist()]

            target_ids = _append_eos(
                [int(x) for x in sample["future_image_ids"]], eos_id
            )
            true_input = true_prompt + target_ids
            if len(true_input) > max_length:
                raise ValueError(
                    f"true triplet length exceeds {max_length} for {transition_id}"
                )
            max_seen = max(max_seen, len(true_input))
            yield {
                "group_id": int(group_id),
                "group_role": 0,
                "control": GROUP_ROLES[0],
                "transition_id": transition_id,
                "input_ids": true_input,
                "labels": [-100] * len(true_prompt) + target_ids,
            }

            perturb_1 = list(future)
            perturb_1[-1] = STATIC_NOOP_ACTION
            perturb_2 = list(future)
            perturb_2[-2:] = [STATIC_NOOP_ACTION, STATIC_NOOP_ACTION]

            if not all(is_schema_valid_action(action) for action in perturb_1):
                raise ValueError(f"invalid perturb_1 action JSON for {transition_id}")
            if not all(is_schema_valid_action(action) for action in perturb_2):
                raise ValueError(f"invalid perturb_2 action JSON for {transition_id}")
            if perturb_1 == future or perturb_2 == future or perturb_1 == perturb_2:
                raise ValueError(f"degenerate triplet plans for {transition_id}")

            frames = torch.tensor(sample["frame_image_ids"], dtype=torch.long)
            num_past = int(sample["num_past_frames"])
            past_vq = [frames[i] for i in range(num_past)]
            previous_prompt: List[int] | None = None
            for role, plan in ((1, perturb_1), (2, perturb_2)):
                prompt = build_fdm_prompt(tokenizer, past_vq, past, plan)
                if prompt is None:
                    raise ValueError(
                        f"failed to build {GROUP_ROLES[role]} prompt for {transition_id}"
                    )
                prompt_ids = [int(x) for x in prompt.tolist()]
                if prompt_ids == true_prompt or (
                    previous_prompt is not None and prompt_ids == previous_prompt
                ):
                    raise ValueError(f"identical triplet prompt for {transition_id}")
                previous_prompt = prompt_ids
                row_input = prompt_ids + target_ids
                if len(row_input) > max_length:
                    raise ValueError(
                        f"{GROUP_ROLES[role]} triplet length exceeds {max_length} "
                        f"for {transition_id}"
                    )
                max_seen = max(max_seen, len(row_input))
                counts[GROUP_ROLES[role]] += 1
                yield {
                    "group_id": int(group_id),
                    "group_role": int(role),
                    "control": GROUP_ROLES[role],
                    "transition_id": transition_id,
                    "input_ids": row_input,
                    "labels": [-100] * len(prompt_ids) + target_ids,
                }
            counts[GROUP_ROLES[0]] += 1

    output = output_dir / "train" / "hf_dataset"
    output.parent.mkdir(parents=True, exist_ok=True)
    triplets = Dataset.from_generator(rows, features=features)
    triplets.save_to_disk(str(output))
    summary = {
        "kind": "fdm_ordinal_triplets",
        "source_dataset": str(dataset_path.resolve()),
        "output_dataset": str(output.resolve()),
        "num_source_samples": len(dataset),
        "num_eligible_sources": len(eligible),
        "num_dropped_ineligible": dropped_ineligible,
        "num_dropped_tail": dropped_tail,
        "num_rows": len(triplets),
        "group_size": 3,
        "world_size_divisor": divisor,
        "max_length": max_seen,
        "static_noop_action": STATIC_NOOP_ACTION,
        "static_noop_sha256": hashlib.sha256(
            STATIC_NOOP_ACTION.encode("utf-8")
        ).hexdigest(),
        "controls": dict(counts),
        "control_order": list(GROUP_ROLES),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--world_size_divisor", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=8192)
    args = parser.parse_args()
    summary = build_triplets(
        args.dataset_path,
        args.output_dir,
        args.tokenizer_path,
        world_size_divisor=args.world_size_divisor,
        max_length=args.max_length,
    )
    summary_path = args.output_dir / "triplet_build.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
