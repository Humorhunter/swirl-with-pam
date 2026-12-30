#!/usr/bin/env python3
"""Build paired true/corrupted-plan FDM SFT rows from the train split only.

Each original training window contributes two rows in order: a positive row with
the canonical FDM prompt and a negative row with a deterministic plan corruption
(copy, no-op, other-run shuffled, other-run length-matched, or one-action
perturbed).  The canonical validation and test splits are never read here.
"""

from __future__ import annotations

import argparse
import hashlib
import random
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

CONTROL_TYPES = (
    "copy",
    "noop",
    "shuffled",
    "shuffled",
    "length_matched",
    "length_matched",
    "perturb_last",
    "perturb_first",
)


def _plan_text(actions: Sequence[str]) -> str:
    return "  ".join(str(action) for action in actions)


def _append_eos(target: List[int], eos_id: int) -> List[int]:
    return target + [eos_id]


def _stable_rng(seed: int, transition_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{transition_id}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _corrupt_action(action: str, tag: str, noop_text: str = "no change") -> str:
    text = str(action)
    return noop_text if text != noop_text else f"{noop_text} [{tag}]"


def _choose_bank_plan(
    index: int,
    *,
    control: str,
    bank: Sequence[Dict[str, Any]],
    rng: random.Random,
    plan_len: int,
    noop_text: str = "no change",
) -> List[str]:
    own_run = bank[index]["run_id"]
    own_actions = bank[index]["future_actions"]
    candidates: List[int] = []
    for _ in range(128):
        candidate = rng.randrange(len(bank))
        if candidate == index or bank[candidate]["run_id"] == own_run:
            continue
        actions = bank[candidate]["future_actions"]
        if len(actions) != plan_len or actions == own_actions:
            continue
        candidates.append(candidate)
        if len(candidates) >= 48:
            break
    if not candidates:
        for candidate in range(len(bank)):
            if candidate == index or bank[candidate]["run_id"] == own_run:
                continue
            actions = bank[candidate]["future_actions"]
            if len(actions) == plan_len and actions != own_actions:
                candidates.append(candidate)
                if len(candidates) >= 48:
                    break
    if not candidates:
        raise ValueError(f"no other-run plan candidate for index {index}")
    if control == "shuffled":
        chosen = candidates[0]
    else:
        target_len = bank[index]["plan_token_len"]
        chosen = min(
            candidates,
            key=lambda candidate: (
                abs(bank[candidate]["plan_token_len"] - target_len),
                candidate,
            ),
        )
    return list(bank[chosen]["future_actions"])


def make_negative_plan(
    index: int,
    *,
    control: str,
    bank: Sequence[Dict[str, Any]],
    rng: random.Random,
    noop_text: str = "no change",
) -> List[str]:
    sample = bank[index]
    future = list(sample["future_actions"])
    past = list(sample["past_actions"])
    plan_len = len(future)
    if control == "copy":
        action = past[-1] if past else noop_text
        return [str(action)] * plan_len
    if control == "noop":
        return [noop_text] * plan_len
    if control in {"shuffled", "length_matched"}:
        return _choose_bank_plan(
            index,
            control=control,
            bank=bank,
            rng=rng,
            plan_len=plan_len,
            noop_text=noop_text,
        )
    if control == "perturb_last":
        plan = list(future)
        plan[-1] = _corrupt_action(plan[-1], "perturb_1", noop_text)
        return plan
    if control == "perturb_first":
        plan = list(future)
        plan[0] = _corrupt_action(plan[0], "perturb_2", noop_text)
        return plan
    raise ValueError(f"unknown control type: {control!r}")


def build_pairs(
    dataset_path: Path,
    output_dir: Path,
    tokenizer_path: str,
    *,
    seed: int = 20261227,
    noop_text: str = "no change",
    max_samples: int | None = None,
) -> Dict[str, Any]:
    assert_not_test_split_path(str(dataset_path))
    dataset = load_from_disk(str(dataset_path))
    if max_samples is not None:
        dataset = dataset.select(range(min(int(max_samples), len(dataset))))
    if any(str(split) != "train" for split in dataset["split"]):
        raise ValueError("contrastive builder accepts train split only")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    eos_id = int(tokenizer.eos_token_id)

    bank: List[Dict[str, Any]] = []
    for sample in dataset:
        future = [str(action) for action in sample["future_actions"]]
        bank.append(
            {
                "run_id": str(sample["run_id"]),
                "transition_id": str(sample["transition_id"]),
                "past_actions": [str(action) for action in sample["past_actions"]],
                "future_actions": future,
                "plan_token_len": len(
                    tokenizer.encode(_plan_text(future), add_special_tokens=False)
                ),
            }
        )

    features = Features(
        {
            "pair_id": Value("int32"),
            "is_negative": Value("int8"),
            "control": Value("string"),
            "transition_id": Value("string"),
            "input_ids": HFSequence(Value("int32")),
            "labels": HFSequence(Value("int32")),
        }
    )
    counts: Counter = Counter()
    max_length = 0

    def rows():
        nonlocal max_length
        for index, sample in enumerate(dataset):
            try:
                true_prompt = [int(x) for x in sample["fdp_prompt_ids"]]
            except Exception:
                frames = torch.tensor(sample["frame_image_ids"], dtype=torch.long)
                num_past = int(sample["num_past_frames"])
                past_vq = [frames[i] for i in range(num_past)]
                prompt = build_fdm_prompt(
                    tokenizer,
                    past_vq,
                    [str(x) for x in sample["past_actions"]],
                    [str(x) for x in sample["future_actions"]],
                )
                if prompt is None:
                    raise ValueError(f"failed to build true prompt for {index}")
                true_prompt = [int(x) for x in prompt.tolist()]
            target_ids = _append_eos(
                [int(x) for x in sample["future_image_ids"]], eos_id
            )
            true_labels = [-100] * len(true_prompt) + target_ids
            true_input = true_prompt + target_ids
            if len(true_input) > 8192:
                raise ValueError(f"true pair length exceeds 8192 at index {index}")
            max_length = max(max_length, len(true_input))
            yield {
                "pair_id": int(index),
                "is_negative": 0,
                "control": "true",
                "transition_id": str(sample["transition_id"]),
                "input_ids": true_input,
                "labels": true_labels,
            }

            true_actions = [str(x) for x in sample["future_actions"]]
            control = CONTROL_TYPES[index % len(CONTROL_TYPES)]
            rng = _stable_rng(seed, str(sample["transition_id"]))
            negative_plan = None
            fallback_controls = [control] + [
                candidate
                for candidate in dict.fromkeys(CONTROL_TYPES)
                if candidate != control
            ]
            for candidate in fallback_controls:
                candidate_plan = make_negative_plan(
                    index,
                    control=candidate,
                    bank=bank,
                    rng=rng,
                    noop_text=noop_text,
                )
                if candidate_plan != true_actions:
                    control = candidate
                    negative_plan = candidate_plan
                    break
            if negative_plan is None:
                raise ValueError(f"could not construct negative plan at index {index}")
            frames = torch.tensor(sample["frame_image_ids"], dtype=torch.long)
            num_past = int(sample["num_past_frames"])
            past_vq = [frames[i] for i in range(num_past)]
            negative_prompt = build_fdm_prompt(
                tokenizer,
                past_vq,
                [str(x) for x in sample["past_actions"]],
                negative_plan,
            )
            if negative_prompt is None:
                raise ValueError(f"failed to build negative prompt at index {index}")
            negative_prompt_ids = [int(x) for x in negative_prompt.tolist()]
            if negative_prompt_ids == true_prompt:
                raise ValueError(f"negative prompt equals true at index {index}")
            negative_labels = [-100] * len(negative_prompt_ids) + target_ids
            negative_input = negative_prompt_ids + target_ids
            if len(negative_input) > 8192:
                raise ValueError(f"negative pair length exceeds 8192 at index {index}")
            max_length = max(max_length, len(negative_input))
            counts[control] += 1
            yield {
                "pair_id": int(index),
                "is_negative": 1,
                "control": control,
                "transition_id": str(sample["transition_id"]),
                "input_ids": negative_input,
                "labels": negative_labels,
            }

    output = output_dir / "train" / "hf_dataset"
    output.parent.mkdir(parents=True, exist_ok=True)
    paired = Dataset.from_generator(rows, features=features)
    paired.save_to_disk(str(output))
    summary = {
        "kind": "fdm_contrastive_pairs",
        "source_dataset": str(dataset_path.resolve()),
        "output_dataset": str(output.resolve()),
        "num_source_samples": len(dataset),
        "num_rows": len(paired),
        "max_length": max_length,
        "seed": seed,
        "noop_text": noop_text,
        "controls": dict(counts),
        "control_order": list(CONTROL_TYPES),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--noop_text", type=str, default="no change")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()
    summary = build_pairs(
        args.dataset_path,
        args.output_dir,
        args.tokenizer_path,
        seed=args.seed,
        noop_text=args.noop_text,
        max_samples=args.max_samples,
    )
    import json

    summary_path = args.output_dir / "pair_build.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
