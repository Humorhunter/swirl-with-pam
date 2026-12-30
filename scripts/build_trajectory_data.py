#!/usr/bin/env python3
"""
Build aligned trajectory windows for the three-body model.

Timeline convention (see src/data/trajectory_windows.py):

    T_i = (O_i, A_i, O_{i+1})

For a window with C past and N future transitions:

    FDM: (O_s..O_{s+C}, A_s..A_{s+C+N-1}) -> O_{s+C+1}..O_{s+C+N}
    IDM: (O_s..O_{s+C+N})                  -> A_{s+C}..A_{s+C+N-1}
    PAM: (A_s..A_{s+C-1})                  -> A_{s+C}..A_{s+C+N-1}

The FDM prompt contains a teacher-forced future action plan. At inference
that plan can be supplied by PAM.

Inputs:
  transitions/count/transitions.jsonl        frame pairs + split
  vq_tokens/actions_index.jsonl              transition_id -> action
  vq_tokens/dominoes/{run}/{frame}.pt        pre-encoded VQ tokens

Outputs (under <root>/tokenized):
  trajectory_fdm/{split}/hf_dataset
  trajectory_idm/{split}/hf_dataset
  trajectory_pam/{split}/hf_dataset
  trajectory.done.json

Usage:
  python scripts/build_trajectory_data.py \
      --dataset_root <root> --tokenizer_path <model> \
      --context_len 3 --gen_len 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from data.trajectory_prompts import (
    build_fdm_prompt,
    build_idm_prompt,
    build_pam_prompt,
    eoi_id_from_tokenizer,
    flat_future_image_ids,
)
from data.trajectory_windows import Transition, TrajectoryWindow, build_windows
from experiment_pipeline.common import ensure_writable_output_root

# ------------------------------------------------------------------ #
# Loading
# ------------------------------------------------------------------ #

def _load_actions(root: Path) -> Dict[str, str]:
    actions_file = root / "vq_tokens" / "actions_index.jsonl"
    actions: Dict[str, str] = {}
    with open(actions_file, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            actions[row["transition_id"]] = row["action"]
    return actions


def _load_transitions(
    root: Path, actions: Dict[str, str]
) -> tuple[List[Transition], int]:
    transitions_file = root / "transitions" / "count" / "transitions.jsonl"
    transitions: List[Transition] = []
    missing_action = 0

    with open(transitions_file, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            action = row.get("action") or actions.get(row["transition_id"])
            if not action:
                missing_action += 1
                continue
            transitions.append(
                Transition(
                    transition_id=row["transition_id"],
                    run_id=row["run_id"],
                    frame_from=int(row["frame_from"]),
                    frame_to=int(row["frame_to"]),
                    action=action,
                    split=row["split"],
                    step=row.get("step"),
                )
            )

    return transitions, missing_action


def _vq_loader(root: Path):
    vq_root = root / "vq_tokens" / "dominoes"
    cache: Dict[tuple[str, int], torch.Tensor] = {}

    def get_vq(run_id: str, frame: int) -> torch.Tensor:
        key = (run_id, frame)
        if key not in cache:
            tensor = torch.load(
                vq_root / run_id / f"{frame:04d}.pt", map_location="cpu"
            )
            cache[key] = tensor.to(dtype=torch.long).reshape(-1)
        return cache[key]

    return get_vq


# ------------------------------------------------------------------ #
# Sample conversion
# ------------------------------------------------------------------ #

def _common_metadata(window: TrajectoryWindow) -> Dict[str, Any]:
    return {
        "transition_id": window.transition_id,
        "run_id": window.run_id,
        "window_start": window.window_start,
        "split": window.split,
        "past_actions": list(window.past_actions),
        "future_actions": list(window.future_actions),
        "num_past_frames": len(window.past_obs_frames),
        "num_future_frames": len(window.future_obs_frames),
        "transition_ids": list(window.transition_ids),
        "past_frame_indices": list(window.past_obs_frames),
        "future_frame_indices": list(window.future_obs_frames),
    }


def _frame_path(run_id: str, frame: int, frame_paths=None) -> str:
    if frame_paths is not None:
        key = (run_id, int(frame))
        if key in frame_paths:
            return str(frame_paths[key])
    return f"frames/dominoes/{run_id}/{int(frame):04d}.png"


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_task_samples(
    window: TrajectoryWindow,
    get_vq,
    tokenizer,
    frame_paths=None,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Build fdm/idm/pam samples for one aligned window."""
    all_frames = list(window.all_obs_frames)
    all_vq = [get_vq(window.run_id, frame) for frame in all_frames]
    c = window.context_len
    n = window.gen_len

    past_vq = all_vq[: c + 1]
    future_vq = all_vq[c + 1 :]
    if len(future_vq) != n:
        raise ValueError(
            f"{window.transition_id}: expected {n} future frames, got {len(future_vq)}"
        )

    eoi_id = eoi_id_from_tokenizer(tokenizer)
    future_image_ids = flat_future_image_ids(future_vq, eoi_id)

    future_action_text = "  ".join(window.future_actions)
    past_action_text = "  ".join(window.past_actions)
    future_action_ids = tokenizer.encode(
        future_action_text, add_special_tokens=False
    )
    past_action_ids = tokenizer.encode(past_action_text, add_special_tokens=False)
    future_action_segments = [
        tokenizer.encode(action, add_special_tokens=False)
        for action in window.future_actions
    ]

    common = _common_metadata(window)
    common.update(
        {
            "past_frame_paths": [
                _frame_path(window.run_id, frame, frame_paths)
                for frame in window.past_obs_frames
            ],
            "future_frame_paths": [
                _frame_path(window.run_id, frame, frame_paths)
                for frame in window.future_obs_frames
            ],
            "action_ids": list(future_action_ids),
            "future_action_ids": list(future_action_ids),
            "future_action_segments": future_action_segments,
            "past_action_ids": list(past_action_ids),
            "raw_action": future_action_text,
            "frame_image_ids": [frame.tolist() for frame in all_vq],
            "future_image_ids": future_image_ids,
            # Kept for the current single-step reward module. The per-frame
            # images above are the authoritative representation.
            "source_image_ids": past_vq[-1].tolist(),
            "target_image_ids": future_vq[0].tolist(),
        }
    )

    fdm_prompt = build_fdm_prompt(
        tokenizer, past_vq, window.past_actions, window.future_actions
    )
    idm_prompt = build_idm_prompt(tokenizer, all_vq)
    pam_prompt = build_pam_prompt(tokenizer, window.past_actions)

    fdm = None
    if fdm_prompt is not None:
        fdm = dict(common)
        fdm["fdp_prompt_ids"] = fdm_prompt.tolist()

    idm = None
    if idm_prompt is not None:
        idm = dict(common)
        idm["idp_prompt_ids"] = idm_prompt.tolist()

    pam = dict(common)
    pam["pam_prompt_ids"] = pam_prompt.tolist()
    if idm_prompt is not None:
        # PAM actions are scored by the frozen inverse-dynamics reward, which
        # needs the observed frame sequence as its prompt.  Keep it separate
        # from the action-history prompt used by the PAM policy itself.
        pam["reward_prompt_ids"] = idm_prompt.tolist()

    return {"trajectory_fdm": fdm, "trajectory_idm": idm, "trajectory_pam": pam}


def _save_task(
    root: Path,
    task: str,
    samples: Sequence[Dict[str, Any]],
    output_root: Optional[Path] = None,
) -> None:
    out_root = (output_root or root) / "tokenized"
    for split in ("train", "val", "id_test", "ood_test"):
        split_samples = [s for s in samples if s["split"] == split]
        if not split_samples:
            continue

        clean = [
            {
                k: (np.array(v, dtype=np.int64) if isinstance(v, list) and v and isinstance(v[0], int) else v)
                for k, v in sample.items()
            }
            for sample in split_samples
        ]
        ds = Dataset.from_list(clean)
        out_dir = out_root / task / split / "hf_dataset"
        ds.save_to_disk(str(out_dir))
        print(f"  {task}/{split}: {len(ds)} -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=str(REPO_ROOT / "models" / "Gemma_2B_Liquid"),
    )
    parser.add_argument("--context_len", type=int, default=3)
    parser.add_argument("--gen_len", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Testing: limit runs")
    parser.add_argument(
        "--output_root",
        type=Path,
        default=None,
        help="Writable root for tokenized outputs and done markers; raw data is read from --dataset_root",
    )
    args = parser.parse_args()
    output_root = ensure_writable_output_root(args.output_root or args.dataset_root)

    if args.context_len < 1 or args.gen_len < 1:
        raise ValueError("--context_len and --gen_len must both be >= 1")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side="left")
    print(f"Tokenizer: vocab={len(tokenizer)}")

    actions = _load_actions(args.dataset_root)
    transitions, missing_action = _load_transitions(args.dataset_root, actions)
    frame_paths: Dict[tuple[str, int], str] = {}
    transitions_path = args.dataset_root / "transitions" / "count" / "transitions.jsonl"
    with open(transitions_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            run_id = row.get("run_id")
            if not run_id:
                continue
            if row.get("image_from") is not None and row.get("frame_from") is not None:
                frame_paths[(str(run_id), int(row["frame_from"]))] = str(row["image_from"])
            if row.get("image_to") is not None and row.get("frame_to") is not None:
                frame_paths[(str(run_id), int(row["frame_to"]))] = str(row["image_to"])
    if args.limit:
        run_ids = list(dict.fromkeys(t.run_id for t in transitions))[: args.limit]
        allowed = set(run_ids)
        transitions = [t for t in transitions if t.run_id in allowed]
        print(f"[TEST] Limited to {len(allowed)} runs")

    stats: Dict[str, int] = {}
    windows = build_windows(
        transitions,
        context_len=args.context_len,
        gen_len=args.gen_len,
        strict=False,
        stats=stats,
    )
    print(
        f"Runs: {len({t.run_id for t in transitions})}, "
        f"windows: {len(windows)}, "
        f"missing actions: {missing_action}, skip stats: {dict(stats)}"
    )

    get_vq = _vq_loader(args.dataset_root)
    samples: Dict[str, List[Dict[str, Any]]] = {
        "trajectory_fdm": [],
        "trajectory_idm": [],
        "trajectory_pam": [],
    }
    conversion_skips: Counter[str] = Counter()

    for window in windows:
        try:
            built = build_task_samples(window, get_vq, tokenizer, frame_paths)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            conversion_skips[str(exc)] += 1
            continue

        for task, sample in built.items():
            if sample is None:
                conversion_skips[task] += 1
                continue
            samples[task].append(sample)

    for task, task_samples in samples.items():
        _save_task(args.dataset_root, task, task_samples, output_root)

    def _sequence_lengths(task: str, task_samples: Sequence[Dict[str, Any]]) -> list[int]:
        prompt_key = {"trajectory_fdm": "fdp_prompt_ids", "trajectory_idm": "idp_prompt_ids", "trajectory_pam": "pam_prompt_ids"}[task]
        lengths = []
        for sample in task_samples:
            prompt = sample.get(prompt_key) or []
            if task == "trajectory_fdm":
                target = sample.get("future_image_ids") or []
            else:
                target = sample.get("future_action_ids") or []
            lengths.append(len(prompt) + len(target) + 1)
        return lengths

    split_counts = {
        task: {
            split: sum(1 for sample in task_samples if sample["split"] == split)
            for split in ("train", "val", "id_test", "ood_test")
        }
        for task, task_samples in samples.items()
    }
    max_sequence_lengths = {
        task: max(_sequence_lengths(task, task_samples), default=0)
        for task, task_samples in samples.items()
    }
    done = {
        "builder_version": "2026-12-22-v1",
        "raw_dataset_root": str(args.dataset_root.resolve()),
        "output_root": str(output_root.resolve()),
        "transitions_sha256": _file_sha256(transitions_path),
        "actions_sha256": _file_sha256(args.dataset_root / "vq_tokens" / "actions_index.jsonl"),
        "context_len": args.context_len,
        "gen_len": args.gen_len,
        "windows": len(windows),
        "missing_action": missing_action,
        "window_skip_stats": dict(stats),
        "conversion_skips": dict(conversion_skips),
        "fdm_total": len(samples["trajectory_fdm"]),
        "idm_total": len(samples["trajectory_idm"]),
        "pam_total": len(samples["trajectory_pam"]),
        "split_counts": split_counts,
        "max_sequence_lengths": max_sequence_lengths,
    }
    out_root = output_root / "tokenized"
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "trajectory.done.json", "w", encoding="utf-8") as f:
        json.dump(done, f, indent=2, ensure_ascii=False)

    print(f"\nBuilt: {done}")
    print(f"Done marker: {out_root / 'trajectory.done.json'}")


if __name__ == "__main__":
    main()
