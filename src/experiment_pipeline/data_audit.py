"""Read-only data audits for raw trajectory data and tokenized task datasets."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .common import atomic_write_json, flatten_mapping, json_safe, stable_hash

CANONICAL_SPLITS = ("train", "val", "id_test", "ood_test")
TASKS = ("fdm", "idm", "pam")
TASK_DATASETS = {
    "fdm": "trajectory_fdm",
    "idm": "trajectory_idm",
    "pam": "trajectory_pam",
}
TASK_PROMPTS = {
    "fdm": "fdp_prompt_ids",
    "idm": "idp_prompt_ids",
    "pam": "pam_prompt_ids",
}
COMMON_FIELDS = (
    "transition_id",
    "run_id",
    "window_start",
    "split",
    "past_actions",
    "future_actions",
    "past_action_ids",
    "future_action_ids",
    "action_ids",
    "raw_action",
    "frame_image_ids",
    "future_image_ids",
    "future_action_segments",
    "num_past_frames",
    "num_future_frames",
    "source_image_ids",
    "target_image_ids",
    "transition_ids",
    "past_frame_indices",
    "future_frame_indices",
    "past_frame_paths",
    "future_frame_paths",
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                rows.append({"_parse_error": f"line {line_no}: {exc}"})
                continue
            rows.append(row)
    return rows


def _to_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _normalize_existing_path(root: str | Path, relative: str) -> Path:
    base = Path(root)
    candidate = base / relative
    if not candidate.exists() and base.name == "tokenized":
        alt = base.parent / relative
        if alt.exists():
            return alt
    return candidate


def _load_raw_transitions(dataset_root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    transitions_path = dataset_root / "transitions" / "count" / "transitions.jsonl"
    actions_path = dataset_root / "vq_tokens" / "actions_index.jsonl"
    if not transitions_path.exists():
        raise FileNotFoundError(f"missing transitions file: {transitions_path}")
    if not actions_path.exists():
        raise FileNotFoundError(f"missing actions index: {actions_path}")
    action_rows = _read_jsonl(actions_path)
    actions: Dict[str, str] = {}
    duplicate_action_ids = 0
    parse_errors: List[str] = []
    for row in action_rows:
        if "_parse_error" in row:
            parse_errors.append(row["_parse_error"])
            continue
        transition_id = row.get("transition_id")
        if not transition_id:
            parse_errors.append("action row without transition_id")
            continue
        if transition_id in actions:
            duplicate_action_ids += 1
        action = row.get("action")
        if isinstance(action, str):
            actions[transition_id] = action
    meta = {
        "actions": actions,
        "duplicate_action_ids": duplicate_action_ids,
        "json_parse_errors": parse_errors,
    }
    return _read_jsonl(transitions_path), meta


def audit_raw_dataset(
    dataset_root: str | Path,
    *,
    context_len: int,
    gen_len: int,
    check_vq_files: bool = True,
    allow_gaps: bool = True,
    frame_token_length: int = 1024,
) -> Dict[str, Any]:
    from data.trajectory_windows import Transition, _group_by_run, _validate_chunk

    if context_len < 1 or gen_len < 1:
        raise ValueError("context_len and gen_len must both be >= 1")
    root = Path(dataset_root)
    transition_rows, action_meta = _load_raw_transitions(root)
    actions = action_meta["actions"]
    malformed_rows: List[str] = list(action_meta["json_parse_errors"])
    invalid_split_rows: List[Dict[str, Any]] = []
    missing_action_ids: List[str] = []
    empty_action_ids: List[str] = []
    transitions: List[Transition] = []
    transition_ids = Counter()
    action_lengths: List[int] = []
    parsed_rows = 0

    for index, row in enumerate(transition_rows):
        if "_parse_error" in row:
            malformed_rows.append(f"transition line: {row['_parse_error']}")
            continue
        parsed_rows += 1
        transition_id = row.get("transition_id")
        run_id = row.get("run_id")
        split = row.get("split")
        if not transition_id or not run_id or split not in CANONICAL_SPLITS:
            invalid_split_rows.append(
                {
                    "index": index,
                    "transition_id": transition_id,
                    "run_id": run_id,
                    "split": split,
                }
            )
            continue
        if transition_id:
            transition_ids[transition_id] += 1
        try:
            frame_from = int(row["frame_from"])
            frame_to = int(row["frame_to"])
        except (KeyError, TypeError, ValueError):
            malformed_rows.append(f"bad frame fields at row {index}")
            continue
        action = row.get("action")
        if action is None:
            action = actions.get(transition_id)
        if not action:
            missing_action_ids.append(transition_id)
            continue
        if not isinstance(action, str):
            malformed_rows.append(f"non-string action at {transition_id}")
            continue
        if not action.strip():
            empty_action_ids.append(transition_id)
            continue
        action_lengths.append(len(action))
        try:
            transitions.append(
                Transition(
                    transition_id=transition_id,
                    run_id=run_id,
                    frame_from=frame_from,
                    frame_to=frame_to,
                    action=action,
                    split=split,
                    step=row.get("step"),
                )
            )
        except ValueError as exc:
            malformed_rows.append(f"{transition_id}: {exc}")

    duplicate_ids = {
        transition_id: count
        for transition_id, count in transition_ids.items()
        if count > 1
    }
    grouped = _group_by_run(transitions)
    split_window_counts: Counter = Counter()
    split_transition_counts: Counter = Counter()
    split_run_sets: Dict[str, Set[str]] = defaultdict(set)
    for transition in transitions:
        split_transition_counts[transition.split] += 1
        split_run_sets[transition.split].add(transition.run_id)

    skip_reasons: Counter = Counter()
    mixed_split_runs: List[str] = []
    non_contiguous_runs: List[str] = []
    non_contiguous_links = 0
    too_short_runs: List[str] = []
    window_frames: Set[Tuple[str, int]] = set()
    windows_by_split: Counter = Counter()
    runs_with_windows: Set[str] = set()
    total_window_starts = 0
    total = context_len + gen_len

    for run_id in sorted(grouped):
        run = grouped[run_id]
        run_splits = {item.split for item in run}
        if len(run_splits) > 1:
            mixed_split_runs.append(run_id)
        for previous, current in zip(run, run[1:]):
            if current.split != previous.split:
                continue
            if current.frame_from != previous.frame_to:
                non_contiguous_links += 1
                if run_id not in non_contiguous_runs:
                    non_contiguous_runs.append(run_id)
        if len(run) < total:
            skip_reasons["too_short"] += 1
            too_short_runs.append(run_id)
            continue
        for start in range(len(run) - total + 1):
            total_window_starts += 1
            chunk = run[start : start + total]
            if any(item.split != chunk[0].split for item in chunk):
                skip_reasons["mixed_split"] += 1
                continue
            reason = _validate_chunk(chunk)
            if reason is not None:
                skip_reasons[reason] += 1
                continue
            split = chunk[0].split
            windows_by_split[split] += 1
            runs_with_windows.add(run_id)
            frame_ids = (chunk[0].frame_from,) + tuple(item.frame_to for item in chunk)
            for frame in frame_ids:
                window_frames.add((run_id, int(frame)))

    vq_missing: List[Dict[str, Any]] = []
    vq_checked = 0
    if check_vq_files:
        vq_root = root / "vq_tokens" / "dominoes"
        for run_id, frame in sorted(window_frames):
            vq_checked += 1
            token_path = vq_root / run_id / f"{frame:04d}.pt"
            if not token_path.exists():
                if len(vq_missing) < 50:
                    vq_missing.append(
                        {"run_id": run_id, "frame": frame, "path": str(token_path)}
                    )
                else:
                    vq_missing.append({"run_id": run_id, "frame": frame, "path": None})
        missing_vq_count = len(vq_missing)
    else:
        missing_vq_count = 0

    split_summary = {}
    for split in CANONICAL_SPLITS:
        split_summary[split] = {
            "transitions": split_transition_counts.get(split, 0),
            "runs": len(split_run_sets.get(split, set())),
            "windows": windows_by_split.get(split, 0),
        }
    for split, count in windows_by_split.items():
        if split not in split_summary:
            split_summary[split] = {
                "transitions": split_transition_counts.get(split, 0),
                "runs": len(split_run_sets.get(split, set())),
                "windows": count,
            }
    for split, count in split_transition_counts.items():
        if split not in split_summary:
            split_summary[split] = {
                "transitions": count,
                "runs": len(split_run_sets.get(split, set())),
                "windows": windows_by_split.get(split, 0),
            }

    invalid_transition_records = (
        len(malformed_rows)
        + len(invalid_split_rows)
        + len(missing_action_ids)
        + len(empty_action_ids)
    )
    total_windows = sum(windows_by_split.values())
    errors: List[str] = []
    warnings: List[str] = []
    if malformed_rows:
        errors.append(f"{len(malformed_rows)} malformed rows")
    if invalid_split_rows:
        errors.append(f"{len(invalid_split_rows)} invalid split rows")
    if missing_action_ids:
        errors.append(f"{len(missing_action_ids)} missing actions")
    if empty_action_ids:
        errors.append(f"{len(empty_action_ids)} empty actions")
    if duplicate_ids:
        errors.append(f"{len(duplicate_ids)} duplicate transition_ids")
    if action_meta["duplicate_action_ids"]:
        errors.append(
            f"{action_meta['duplicate_action_ids']} duplicate action-index ids"
        )
    if mixed_split_runs:
        errors.append(f"{len(mixed_split_runs)} runs mix splits")
    if missing_vq_count:
        errors.append(f"{missing_vq_count} missing VQ frame files")
    if total_windows == 0:
        errors.append("no valid windows")
    if non_contiguous_links:
        message = f"{non_contiguous_links} non-contiguous transition links"
        if allow_gaps:
            warnings.append(message + " (affected windows skipped)")
        else:
            errors.append(message)
    if too_short_runs:
        warnings.append(f"{len(too_short_runs)} runs shorter than C+N")

    action_lengths_sorted = sorted(action_lengths)
    report = {
        "kind": "raw_data_audit",
        "root": str(root),
        "params": {
            "context_len": context_len,
            "gen_len": gen_len,
            "frame_token_length": frame_token_length,
            "check_vq_files": check_vq_files,
            "allow_gaps": allow_gaps,
        },
        "summary": {
            "num_transition_rows": len(transition_rows),
            "num_parsed_transition_rows": parsed_rows,
            "num_valid_transitions": len(transitions),
            "num_action_rows": len(actions),
            "num_unique_actions": len(set(transitions and [t.action for t in transitions])),
            "num_runs": len(grouped),
            "num_runs_with_windows": len(runs_with_windows),
            "num_windows": total_windows,
            "num_window_starts": total_window_starts,
            "num_skip_too_short": skip_reasons.get("too_short", 0),
            "num_skip_mixed_split": skip_reasons.get("mixed_split", 0),
            "num_skip_non_contiguous_frames": skip_reasons.get(
                "non_contiguous_frames", 0
            ),
            "num_skip_other": sum(
                value
                for key, value in skip_reasons.items()
                if key
                not in {"too_short", "mixed_split", "non_contiguous_frames"}
            ),
            "num_duplicate_transition_ids": len(duplicate_ids),
            "num_duplicate_action_ids": action_meta["duplicate_action_ids"],
            "num_malformed_rows": len(malformed_rows),
            "num_invalid_split_rows": len(invalid_split_rows),
            "num_missing_actions": len(missing_action_ids),
            "num_empty_actions": len(empty_action_ids),
            "num_mixed_split_runs": len(mixed_split_runs),
            "num_non_contiguous_runs": len(non_contiguous_runs),
            "num_non_contiguous_links": non_contiguous_links,
            "num_too_short_runs": len(too_short_runs),
            "vq_checked": vq_checked,
            "num_missing_vq_frames": missing_vq_count,
            "action_min_chars": action_lengths_sorted[0]
            if action_lengths_sorted
            else None,
            "action_max_chars": action_lengths_sorted[-1]
            if action_lengths_sorted
            else None,
            "action_mean_chars": (
                sum(action_lengths_sorted) / len(action_lengths_sorted)
                if action_lengths_sorted
                else None
            ),
            "num_windows_train": windows_by_split.get("train", 0),
            "num_windows_val": windows_by_split.get("val", 0),
            "num_windows_id_test": windows_by_split.get("id_test", 0),
            "num_windows_ood_test": windows_by_split.get("ood_test", 0),
        },
        "splits": split_summary,
        "window_skip_reasons": dict(sorted(skip_reasons.items())),
        "task_view_windows": {
            task: {
                split: split_summary.get(split, {}).get("windows", 0)
                for split in split_summary
            }
            for task in TASKS
        },
        "problems": {
            "malformed_rows": malformed_rows[:50],
            "invalid_split_rows": invalid_split_rows[:50],
            "missing_action_ids": missing_action_ids[:50],
            "empty_action_ids": empty_action_ids[:50],
            "duplicate_transition_ids": sorted(duplicate_ids)[:50],
            "mixed_split_runs": mixed_split_runs[:50],
            "non_contiguous_runs": non_contiguous_runs[:50],
            "too_short_runs": too_short_runs[:50],
            "missing_vq_frames": vq_missing[:50],
            "missing_vq_frames_overflow": max(0, missing_vq_count - 50),
        },
        "errors": errors,
        "warnings": warnings,
        "passed": len(errors) == 0,
    }
    return json_safe(report)


def _task_required_fields(task: str) -> List[str]:
    required = list(COMMON_FIELDS) + [TASK_PROMPTS[task]]
    if task == "pam":
        required.append("reward_prompt_ids")
    return required


def _validate_tokenized_sample(
    task: str,
    sample: Mapping[str, Any],
    *,
    split: str,
    context_len: int,
    gen_len: int,
    frame_token_length: int,
    eoi_id: Optional[int],
    eos_id: Optional[int],
    raw_dataset_root: Optional[Path] = None,
) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    missing = [field for field in _task_required_fields(task) if field not in sample]
    if missing:
        errors.extend(f"missing:{field}" for field in missing)
        return errors, []
    transition_id = str(sample.get("transition_id", ""))
    if not transition_id:
        errors.append("empty_transition_id")
    if str(sample.get("split")) != split:
        errors.append("split_mismatch")
    if int(sample.get("num_past_frames", -1)) != context_len + 1:
        errors.append("num_past_frames_mismatch")
    if int(sample.get("num_future_frames", -1)) != gen_len:
        errors.append("num_future_frames_mismatch")
    past_actions = _to_list(sample.get("past_actions"))
    future_actions = _to_list(sample.get("future_actions"))
    if len(past_actions) != context_len:
        errors.append("past_actions_len_mismatch")
    if len(future_actions) != gen_len:
        errors.append("future_actions_len_mismatch")
    segments = _to_list(sample.get("future_action_segments"))
    if len(segments) != gen_len or any(len(_to_list(seg)) == 0 for seg in segments):
        errors.append("future_action_segments_mismatch")
    future_action_ids = _to_list(sample.get("future_action_ids"))
    if not future_action_ids:
        errors.append("empty_future_action_ids")
    if _to_list(sample.get("action_ids")) != future_action_ids:
        errors.append("action_ids_mismatch")
    frames = [_to_list(frame) for frame in _to_list(sample.get("frame_image_ids"))]
    if len(frames) != context_len + gen_len + 1:
        errors.append("frame_count_mismatch")
    if any(len(frame) != frame_token_length for frame in frames):
        errors.append("frame_token_length_mismatch")

    transition_ids = _to_list(sample.get("transition_ids"))
    if len(transition_ids) != context_len + gen_len or any(
        not str(item) for item in transition_ids
    ):
        errors.append("transition_ids_mismatch")
    elif len(set(map(str, transition_ids))) != len(transition_ids):
        errors.append("duplicate_transition_ids")

    past_indices = [int(x) for x in _to_list(sample.get("past_frame_indices"))]
    future_indices = [int(x) for x in _to_list(sample.get("future_frame_indices"))]
    if len(past_indices) != context_len + 1:
        errors.append("past_frame_indices_mismatch")
    if len(future_indices) != gen_len:
        errors.append("future_frame_indices_mismatch")
    all_indices = past_indices + future_indices
    if len(all_indices) == len(frames):
        if len(set(all_indices)) != len(all_indices):
            errors.append("duplicate_frame_indices")
        if any(b <= a for a, b in zip(all_indices, all_indices[1:])):
            errors.append("non_increasing_frame_indices")

    past_paths = [str(x) for x in _to_list(sample.get("past_frame_paths"))]
    future_paths = [str(x) for x in _to_list(sample.get("future_frame_paths"))]
    if len(past_paths) != context_len + 1 or any(not x for x in past_paths):
        errors.append("past_frame_paths_mismatch")
    if len(future_paths) != gen_len or any(not x for x in future_paths):
        errors.append("future_frame_paths_mismatch")
    if raw_dataset_root is not None:
        for relative in past_paths + future_paths:
            if not (Path(raw_dataset_root) / relative).is_file():
                errors.append("missing_frame_path")
                break
    num_past_frames = int(sample.get("num_past_frames", context_len + 1))
    if len(frames) > num_past_frames:
        future_frames = frames[num_past_frames:]
        if _to_list(sample.get("source_image_ids")) != frames[num_past_frames - 1]:
            errors.append("source_image_mismatch")
        if future_frames and _to_list(sample.get("target_image_ids")) != future_frames[0]:
            errors.append("target_image_mismatch")
        if eoi_id is not None:
            expected_future: List[int] = []
            for frame in future_frames:
                expected_future.extend(int(token) for token in frame)
                expected_future.append(int(eoi_id))
            if _to_list(sample.get("future_image_ids")) != expected_future:
                errors.append("future_image_ids_mismatch")
    prompt_key = TASK_PROMPTS[task]
    if not _to_list(sample.get(prompt_key)):
        errors.append("empty_prompt")
    if task == "pam" and not _to_list(sample.get("reward_prompt_ids")):
        errors.append("empty_reward_prompt")
    return errors, [transition_id] if transition_id else []


def audit_tokenized_datasets(
    dataset_root: str | Path,
    *,
    context_len: int,
    gen_len: int,
    frame_token_length: int = 1024,
    eoi_id: Optional[int] = None,
    eos_id: Optional[int] = None,
    tasks: Sequence[str] = TASKS,
    splits: Optional[Sequence[str]] = None,
    include_sft: bool = True,
    max_samples_per_dataset: Optional[int] = None,
    require_splits: Sequence[str] = ("train", "val"),
    tokenized_root: Optional[str | Path] = None,
    raw_dataset_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    root = Path(dataset_root)
    if tokenized_root is None:
        tokenized_root = root / "tokenized" if root.name != "tokenized" else root
    else:
        tokenized_root = Path(tokenized_root)
    raw_root = Path(raw_dataset_root) if raw_dataset_root is not None else None
    scan_splits = list(splits or CANONICAL_SPLITS)
    report: Dict[str, Any] = {
        "kind": "tokenized_data_audit",
        "root": str(tokenized_root),
        "params": {
            "dataset_root": str(root),
            "tokenized_root": str(tokenized_root),
            "raw_dataset_root": str(raw_root) if raw_root is not None else None,
            "context_len": context_len,
            "gen_len": gen_len,
            "frame_token_length": frame_token_length,
            "eoi_id": eoi_id,
            "eos_id": eos_id,
            "tasks": list(tasks),
            "splits": scan_splits,
            "include_sft": include_sft,
            "max_samples_per_dataset": max_samples_per_dataset,
            "require_splits": list(require_splits),
        },
        "datasets": {},
        "sft": {},
        "alignment": {},
        "errors": [],
        "warnings": [],
    }
    transition_sets: Dict[Tuple[str, str], Set[str]] = {}
    duplicate_counts: Dict[str, int] = {}
    missing_datasets: List[str] = []

    for split in scan_splits:
        for task in tasks:
            key = f"{task}/{split}"
            path = tokenized_root / TASK_DATASETS[task] / split / "hf_dataset"
            info: Dict[str, Any] = {
                "path": str(path),
                "exists": path.exists(),
                "samples": 0,
                "scanned": 0,
                "truncated": False,
                "field_errors": {},
                "invalid_samples": 0,
                "duplicate_transition_ids": 0,
            }
            if not path.exists():
                missing_datasets.append(key)
                report["datasets"][key] = info
                continue
            from datasets import load_from_disk

            dataset = load_from_disk(str(path))
            info["samples"] = len(dataset)
            limit = info["samples"]
            if max_samples_per_dataset is not None:
                limit = min(limit, int(max_samples_per_dataset))
                info["truncated"] = limit < info["samples"]
            seen: Set[str] = set()
            duplicate_count = 0
            for index in range(limit):
                sample = dataset[index]
                errors, ids = _validate_tokenized_sample(
                    task,
                    sample,
                    split=split,
                    context_len=context_len,
                    gen_len=gen_len,
                    frame_token_length=frame_token_length,
                    eoi_id=eoi_id,
                    eos_id=eos_id,
                    raw_dataset_root=raw_root,
                )
                for error in errors:
                    info["field_errors"][error] = info["field_errors"].get(error, 0) + 1
                if errors:
                    info["invalid_samples"] += 1
                for transition_id in ids:
                    if transition_id in seen:
                        duplicate_count += 1
                    seen.add(transition_id)
            info["scanned"] = limit
            info["duplicate_transition_ids"] = duplicate_count
            duplicate_counts[key] = duplicate_count
            transition_sets[(task, split)] = seen
            report["datasets"][key] = info

    for split in scan_splits:
        present = {
            task: transition_sets[(task, split)]
            for task in tasks
            if (task, split) in transition_sets
        }
        if len(present) < 2:
            report["alignment"][split] = {"compared_tasks": sorted(present)}
            continue
        reference_task = sorted(present)[0]
        reference_ids = present[reference_task]
        differences = {}
        for task in sorted(present):
            if task == reference_task:
                continue
            ids = present[task]
            differences[task] = {
                "missing_from_task": len(reference_ids - ids),
                "extra_in_task": len(ids - reference_ids),
            }
        identical = all(
            item["missing_from_task"] == 0 and item["extra_in_task"] == 0
            for item in differences.values()
        )
        report["alignment"][split] = {
            "compared_tasks": sorted(present),
            "reference_task": reference_task,
            "identical": identical,
            "differences": differences,
        }

    overlap: Dict[str, Any] = {}
    for split_a, split_b in (
        ("train", "val"),
        ("train", "id_test"),
        ("train", "ood_test"),
        ("val", "id_test"),
        ("val", "ood_test"),
        ("id_test", "ood_test"),
    ):
        if split_a not in scan_splits or split_b not in scan_splits:
            continue
        ids_a = set().union(
            *(transition_sets.get((task, split_a), set()) for task in tasks)
        )
        ids_b = set().union(
            *(transition_sets.get((task, split_b), set()) for task in tasks)
        )
        overlap[f"{split_a}__{split_b}"] = len(ids_a & ids_b)
    report["split_overlap"] = overlap
    report["duplicate_transition_ids"] = duplicate_counts

    sft_summary: Dict[str, Any] = {}
    if include_sft:
        for task in tasks:
            for split in scan_splits:
                key = f"{task}/{split}"
                path = (
                    tokenized_root
                    / f"trajectory_sft_{task}"
                    / split
                    / "hf_dataset"
                )
                info = {
                    "path": str(path),
                    "exists": path.exists(),
                    "samples": 0,
                    "scanned": 0,
                    "field_errors": {},
                    "invalid_samples": 0,
                    "transition_ids": set(),
                }
                if not path.exists():
                    info.pop("transition_ids")
                    sft_summary[key] = info
                    continue
                from datasets import load_from_disk

                dataset = load_from_disk(str(path))
                info["samples"] = len(dataset)
                limit = info["samples"]
                if max_samples_per_dataset is not None:
                    limit = min(limit, int(max_samples_per_dataset))
                ids: Set[str] = set()
                seen: Set[str] = set()
                for index in range(limit):
                    sample = dataset[index]
                    errors: List[str] = []
                    for field in (
                        "input_ids",
                        "labels",
                        "attention_mask",
                        "task",
                        "transition_id",
                        "run_id",
                    ):
                        if field not in sample:
                            errors.append(f"missing:{field}")
                    if str(sample.get("task")) != task:
                        errors.append("task_mismatch")
                    input_ids = _to_list(sample.get("input_ids"))
                    labels = _to_list(sample.get("labels"))
                    mask = _to_list(sample.get("attention_mask"))
                    if len(input_ids) != len(labels) or len(input_ids) != len(mask):
                        errors.append("length_mismatch")
                    if not input_ids or not labels:
                        errors.append("empty_sequence")
                    else:
                        valid_positions = [
                            idx for idx, value in enumerate(labels) if int(value) != -100
                        ]
                        if not valid_positions:
                            errors.append("no_supervised_target")
                        else:
                            first_valid = valid_positions[0]
                            if first_valid == 0:
                                errors.append("no_prompt_prefix")
                            if any(int(value) != -100 for value in labels[:first_valid]):
                                errors.append("non_prefix_ignore_mismatch")
                            if any(
                                int(a) != int(b)
                                for a, b in zip(input_ids[first_valid:], labels[first_valid:])
                            ):
                                errors.append("target_input_mismatch")
                            if any(int(value) == -100 for value in labels[first_valid + 1 :]):
                                errors.append("unexpected_negative_label")
                            if any(int(value) == -100 for value in labels[first_valid:]):
                                errors.append("gap_in_target_labels")
                            if eos_id is not None and int(labels[-1]) != int(eos_id) and task in ("idm", "pam"):
                                errors.append("missing_eos_suffix")
                            if task == "fdm":
                                expected_valid = gen_len * (frame_token_length + 1) + 1
                                if len(valid_positions) != expected_valid:
                                    errors.append("fdm_target_length_mismatch")
                            elif len(valid_positions) < 2:
                                errors.append("action_target_too_short")
                    if any(int(value) not in (0, 1) for value in mask):
                        errors.append("bad_attention_mask")
                    for error in errors:
                        info["field_errors"][error] = (
                            info["field_errors"].get(error, 0) + 1
                        )
                    if errors:
                        info["invalid_samples"] += 1
                    transition_id = str(sample.get("transition_id", ""))
                    if transition_id:
                        if transition_id in seen:
                            info["field_errors"]["duplicate_transition_id"] = (
                                info["field_errors"].get("duplicate_transition_id", 0)
                                + 1
                            )
                        seen.add(transition_id)
                        ids.add(transition_id)
                info["scanned"] = limit
                info["transition_ids"] = ids
                sft_summary[key] = info

        combined: Dict[str, Any] = {}
        for split in scan_splits:
            path = tokenized_root / "trajectory_sft" / split / "hf_dataset"
            info = {
                "path": str(path),
                "exists": path.exists(),
                "samples": 0,
                "scanned": 0,
                "task_counts": {},
                "invalid_samples": 0,
            }
            if path.exists():
                from datasets import load_from_disk

                dataset = load_from_disk(str(path))
                info["samples"] = len(dataset)
                limit = info["samples"]
                if max_samples_per_dataset is not None:
                    limit = min(limit, int(max_samples_per_dataset))
                counts: Counter = Counter()
                for index in range(limit):
                    sample = dataset[index]
                    task = str(sample.get("task", ""))
                    counts[task] += 1
                    if task not in tasks:
                        info["invalid_samples"] += 1
                info["scanned"] = limit
                info["task_counts"] = dict(sorted(counts.items()))
            combined[split] = info
        report["sft"] = {
            "task_specific": {
                key: {k: v for k, v in value.items() if k != "transition_ids"}
                for key, value in sft_summary.items()
            },
            "combined": combined,
        }

        for split in scan_splits:
            for task in tasks:
                key = f"{task}/{split}"
                info = sft_summary.get(key)
                if not info or not info["exists"]:
                    continue
                if info["samples"] == 0:
                    report["errors"].append(f"{key}: empty SFT dataset")
                if info["invalid_samples"]:
                    report["errors"].append(
                        f"{key}: {info['invalid_samples']} invalid SFT samples"
                    )
                if split in ("train", "val") and info["samples"] == 0:
                    missing_datasets.append(f"trajectory_sft_{task}/{split}")
        for split_a, split_b in (
            ("train", "val"),
            ("train", "id_test"),
            ("train", "ood_test"),
            ("val", "id_test"),
            ("val", "ood_test"),
        ):
            if split_a not in scan_splits or split_b not in scan_splits:
                continue
            for task in tasks:
                ids_a = sft_summary.get(f"{task}/{split_a}", {}).get(
                    "transition_ids", set()
                )
                ids_b = sft_summary.get(f"{task}/{split_b}", {}).get(
                    "transition_ids", set()
                )
                count = len(ids_a & ids_b)
                if count:
                    report["errors"].append(
                        f"SFT {task} split overlap {split_a}/{split_b}: {count}"
                    )
        for split in scan_splits:
            for task in tasks:
                sft_key = f"{task}/{split}"
                ids = sft_summary.get(sft_key, {}).get("transition_ids", set())
                trajectory_ids = transition_sets.get((task, split), set())
                if ids and trajectory_ids and not ids.issubset(trajectory_ids):
                    report["errors"].append(
                        f"{sft_key}: SFT ids not subset of trajectory ids"
                    )

    for key in missing_datasets:
        split = key.split("/")[-1]
        report["warnings"].append(f"missing dataset: {key}")
    for split in require_splits:
        if split not in scan_splits:
            continue
        for task in tasks:
            if not (tokenized_root / TASK_DATASETS[task] / split / "hf_dataset").exists():
                report["errors"].append(f"missing required dataset: {task}/{split}")
            if include_sft and not (
                tokenized_root / f"trajectory_sft_{task}" / split / "hf_dataset"
            ).exists():
                report["errors"].append(
                    f"missing required SFT dataset: {task}/{split}"
                )
    for key, info in report["datasets"].items():
        if info["exists"] and info["samples"] == 0:
            report["errors"].append(f"{key}: empty dataset")
        if info["invalid_samples"]:
            report["errors"].append(
                f"{key}: {info['invalid_samples']} invalid samples"
            )
        if info["duplicate_transition_ids"]:
            report["errors"].append(
                f"{key}: {info['duplicate_transition_ids']} duplicate transition ids"
            )
    for split, alignment in report["alignment"].items():
        if alignment.get("identical") is False:
            report["errors"].append(f"{split}: task transition_id sets differ")
    for pair, count in overlap.items():
        if count:
            report["errors"].append(f"split overlap {pair}: {count}")

    task_counts = {}
    for task in tasks:
        task_counts[task] = {
            split: report["datasets"].get(f"{task}/{split}", {}).get("samples", 0)
            for split in scan_splits
        }
    report["task_counts"] = task_counts
    report["summary"] = {
        "num_datasets_present": sum(
            1 for info in report["datasets"].values() if info["exists"]
        ),
        "num_datasets_expected": len(tasks) * len(scan_splits),
        "num_samples_total": sum(
            info["samples"] for info in report["datasets"].values() if info["exists"]
        ),
        "num_invalid_samples_total": sum(
            info["invalid_samples"]
            for info in report["datasets"].values()
            if info["exists"]
        ),
        "num_field_errors_total": sum(
            sum(info["field_errors"].values())
            for info in report["datasets"].values()
            if info["exists"]
        ),
        "num_duplicate_transition_ids_total": sum(duplicate_counts.values()),
        "num_split_overlaps": sum(1 for count in overlap.values() if count),
        "num_missing_datasets": len(missing_datasets),
        "task_counts": task_counts,
    }
    report["passed"] = len(report["errors"]) == 0
    return json_safe(report)


def audit_report_rows(report: Mapping[str, Any]) -> List[Tuple[str, Any]]:
    rows: List[Tuple[str, Any]] = []
    for key, value in flatten_mapping(report.get("summary", {})).items():
        rows.append((key, value))
    for split, info in sorted((report.get("splits") or {}).items()):
        for key, value in flatten_mapping(info, prefix=f"split/{split}").items():
            rows.append((key, value))
    for key, value in flatten_mapping(report.get("metrics", {})).items():
        rows.append((key, value))
    rows.append(("passed", bool(report.get("passed"))))
    return rows


def write_audit_report(
    report: Mapping[str, Any],
    output_json: str | Path,
    output_csv: Optional[str | Path] = None,
) -> None:
    atomic_write_json(output_json, dict(report))
    if output_csv is not None:
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "value"])
            for key, value in audit_report_rows(report):
                writer.writerow([key, value])
