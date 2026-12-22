"""Non-mutating readiness checks for staged experiment configurations."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from .common import ConfigError

TEST_SPLITS = {"id_test", "ood_test"}
KNOWN_STAGE_TYPES = {
    "audit_data",
    "build_trajectory",
    "build_sft",
    "sft",
    "audit_reward",
    "train_fdm",
    "train_idm",
    "train_pam",
    "train_three_body",
    "eval",
    "aggregate",
}
STAGE_SCRIPTS = {
    "audit_data": ["scripts/audit_data.py", "src/experiment_pipeline/data_audit.py"],
    "build_trajectory": ["scripts/build_trajectory_data.py"],
    "build_sft": ["scripts/build_sft_data.py"],
    "sft": ["scripts/sft_trajectory.py"],
    "audit_reward": ["scripts/audit_reward.py", "src/experiment_pipeline/reward_audit.py"],
    "train_fdm": ["src/grpo/train_grpo.py", "src/grpo/grpo_trainer.py"],
    "train_idm": ["src/grpo_idp/train_grpo.py", "src/grpo_idp/grpo_trainer.py"],
    "train_pam": ["src/grpo_pam/train_grpo.py"],
    "train_three_body": ["src/grpo/three_body_train.py"],
    "eval": ["scripts/evaluate_trajectory.py"],
    "aggregate": ["scripts/aggregate_eval.py"],
}
CHECKPOINT_KEYS = {
    "model_path",
    "reward_model_path",
    "ref_model_path",
    "pam_model_path",
    "idp_reward_model_path",
    "fdm_checkpoint",
    "idm_checkpoint",
    "pam_checkpoint",
}
DATA_PATH_KEYS = {
    "data_path",
    "dataset_path",
    "eval_dataset_path",
    "dataset_paths",
    "tokenizer_path",
}


def _abs_path(repo_root: Path, value: str | Path) -> str:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return os.path.abspath(str(path))


def _contains_test_split(value: Any) -> bool:
    if isinstance(value, str):
        tokens = set(re.split(r"[\\/]+", value))
        if value in TEST_SPLITS:
            return True
        return bool(tokens & TEST_SPLITS)
    if isinstance(value, list):
        return any(_contains_test_split(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_test_split(item) for item in value.values())
    return False


def _stage_keys(config: Mapping[str, Any]) -> Dict[str, tuple[int, Mapping[str, Any]]]:
    keys: Dict[str, tuple[int, Mapping[str, Any]]] = {}
    for round_index, stages in enumerate(config.get("rounds") or []):
        for spec in stages:
            name = str(spec.get("name", ""))
            keys[f"r{round_index}_{name}"] = (round_index, spec)
    return keys


def _path_values(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _path_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _path_values(item)


def _checkpoint_paths(
    repo_root: Path,
    defaults: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> List[tuple[str, str]]:
    paths: List[tuple[str, str]] = []
    for key in sorted(CHECKPOINT_KEYS):
        value = spec.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            if value == "initial":
                paths.append((key, _abs_path(repo_root, defaults["model_path"])))
            else:
                paths.append((key, _abs_path(repo_root, value)))
        elif isinstance(value, Mapping) and value.get("source") == "initial":
            paths.append((key, _abs_path(repo_root, defaults["model_path"])))
    return paths


def _data_paths(
    repo_root: Path,
    defaults: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> List[tuple[str, str]]:
    paths: List[tuple[str, str]] = []
    stage_type = str(spec.get("type", ""))
    if stage_type in {"audit_data", "build_trajectory", "build_sft"}:
        paths.append(("dataset_root", _abs_path(repo_root, defaults.get("dataset_root", ""))))
    for key in sorted(DATA_PATH_KEYS):
        if key in spec and spec[key] is not None:
            for value in _path_values(spec[key]):
                paths.append((key, _abs_path(repo_root, value)))
    if stage_type == "train_three_body":
        for key in ("fdm_dataset_path", "idm_dataset_path", "pam_dataset_path"):
            if spec.get(key) is not None:
                paths.append((key, _abs_path(repo_root, spec[key])))
    return paths


def preflight_pipeline(
    config: Mapping[str, Any],
    repo_root: str | Path,
    *,
    allow_test: bool = False,
    experiment_root: Optional[str | Path] = None,
    check_paths: bool = True,
) -> Dict[str, Any]:
    """Validate stage dependencies and, optionally, external path readiness."""
    root = Path(repo_root)
    errors: List[str] = []
    warnings: List[str] = []
    stage_report: List[Dict[str, Any]] = []
    defaults = dict(config.get("defaults") or {})
    if "rounds" not in config:
        config = {**config, "rounds": [list(config.get("pipeline") or [])]}
    keys = _stage_keys(config)

    if not defaults.get("output_root"):
        errors.append("defaults.output_root is required")
    else:
        output_root = Path(
            _abs_path(
                root,
                experiment_root if experiment_root is not None else defaults["output_root"],
            )
        )
        parent = output_root.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if check_paths and not os.access(parent, os.W_OK):
            errors.append(f"output_root parent is not writable: {parent}")

    if not allow_test:
        for round_index, stages in enumerate(config["rounds"]):
            for spec in stages:
                name = str(spec.get("name", ""))
                if _contains_test_split(spec):
                    errors.append(
                        f"r{round_index}_{name} references held-out id_test/ood_test; "
                        "pass --allow-test for final test evaluation"
                    )

    for round_index, stages in enumerate(config["rounds"]):
        seen: Set[str] = set()
        for position, spec in enumerate(stages):
            name = str(spec.get("name", ""))
            stage_type = str(spec.get("type", ""))
            stage_key = f"r{round_index}_{name}"
            stage_errors: List[str] = []
            if not name:
                errors.append(f"round {round_index} stage {position} is missing name")
                continue
            if name in seen:
                errors.append(f"duplicate stage name {name!r} in round {round_index}")
            seen.add(name)
            if stage_type not in KNOWN_STAGE_TYPES:
                errors.append(f"{stage_key}: unknown stage type {stage_type!r}")

            for key in sorted(CHECKPOINT_KEYS):
                value = spec.get(key)
                if not isinstance(value, Mapping):
                    continue
                source = str(value.get("source", ""))
                if source not in {"stage", "standalone", "three_body"}:
                    continue
                target = str(value.get("name", ""))
                target_round = int(value.get("round", round_index))
                target_key = f"r{target_round}_{target}"
                if target_key not in keys:
                    stage_errors.append(
                        f"{stage_key}.{key} references unknown stage {target_key}"
                    )
                elif target_round == round_index:
                    target_position = next(
                        index
                        for index, item in enumerate(stages)
                        if str(item.get("name", "")) == target
                    )
                    if target_position >= position:
                        stage_errors.append(
                            f"{stage_key}.{key} must reference an earlier stage, "
                            f"got {target_key}"
                        )
                if source == "three_body" and value.get("phase") not in {"fdm", "idm", "pam"}:
                    stage_errors.append(
                        f"{stage_key}.{key} requires phase fdm/idm/pam"
                    )

            if stage_type == "aggregate":
                for input_spec in spec.get("inputs") or []:
                    if isinstance(input_spec, str) and not any(
                        sep in input_spec for sep in ("/", "\\")
                    ):
                        input_key = f"r{round_index}_{input_spec}"
                        if input_key not in keys:
                            stage_errors.append(
                                f"{stage_key} aggregate input references unknown stage {input_key}"
                            )

            if check_paths:
                for relative in STAGE_SCRIPTS.get(stage_type, []):
                    if not (root / relative).exists():
                        stage_errors.append(f"{stage_key}: missing code path {relative}")
                python = str(defaults.get("python") or "python")
                if os.sep in python:
                    if not Path(python).exists():
                        stage_errors.append(f"python executable does not exist: {python}")
                elif shutil.which(python) is None:
                    stage_errors.append(f"python executable not found on PATH: {python}")
                for key, path in _data_paths(root, defaults, spec) + _checkpoint_paths(
                    root, defaults, spec
                ):
                    if not Path(path).exists():
                        stage_errors.append(
                            f"{stage_key}.{key} path does not exist: {path}"
                        )

            for message in stage_errors:
                errors.append(message)
            stage_report.append(
                {
                    "stage": stage_key,
                    "type": stage_type,
                    "position": position,
                    "ok": not stage_errors,
                    "errors": stage_errors,
                }
            )

    return {
        "ready": not errors,
        "errors": errors,
        "warnings": warnings,
        "stage_count": len(stage_report),
        "stages": stage_report,
    }
