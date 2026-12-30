"""Non-mutating readiness checks for staged experiment configurations."""

from __future__ import annotations

import hashlib
import importlib.util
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
    "compare_arms",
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
    "compare_arms": ["scripts/compare_arms.py"],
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
    "raw_dataset_root",
    "tokenized_root",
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
    if stage_type in {"audit_data", "build_trajectory"} and defaults.get("raw_dataset_root"):
        paths.append(
            (
                "raw_dataset_root",
                _abs_path(repo_root, defaults.get("raw_dataset_root", "")),
            )
        )
    for key in sorted(DATA_PATH_KEYS):
        if key in spec and spec[key] is not None:
            for value in _path_values(spec[key]):
                paths.append((key, _abs_path(repo_root, value)))
    if stage_type == "train_three_body":
        for key in ("fdm_dataset_path", "idm_dataset_path", "pam_dataset_path"):
            if spec.get(key) is not None:
                paths.append((key, _abs_path(repo_root, spec[key])))
    return paths


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_assets(
    config: Mapping[str, Any],
    repo_root: Path,
) -> Dict[str, Any]:
    """Check optional paper assets when a config declares an ``assets`` block."""
    assets = config.get("assets")
    if not isinstance(assets, Mapping):
        return {"enabled": False, "ok": True, "errors": [], "checks": {}}
    errors: List[str] = []
    checks: Dict[str, Any] = {}

    def abs_path(value: str | Path) -> Path:
        return Path(_abs_path(repo_root, value))

    for key in ("vq_vae_config_path", "vq_vae_checkpoint_path", "lpips_checkpoint"):
        value = assets.get(key)
        if not value:
            continue
        path = abs_path(value)
        exists = path.is_file()
        checks[key] = {"path": str(path), "exists": exists}
        if not exists:
            errors.append(f"asset {key} does not exist: {path}")
        expected = assets.get(f"{key}_sha256")
        if exists and expected:
            actual = _sha256(path)
            checks[key]["sha256"] = actual
            checks[key]["sha256_ok"] = actual == expected
            if actual != expected:
                errors.append(
                    f"asset {key} sha256 mismatch: expected {expected}, got {actual}"
                )

    if assets.get("require_vq_import"):
        for module in ("torch", "yaml", "transformers"):
            present = importlib.util.find_spec(module) is not None
            checks[f"module:{module}"] = {"present": present}
            if not present:
                errors.append(f"required VQ module not importable: {module}")
        vq_module = repo_root / "src" / "domino" / "vqgan.py"
        checks["module:local_vq"] = {"present": vq_module.is_file()}
        if not vq_module.is_file():
            errors.append(f"missing local VQ module: {vq_module}")

    if assets.get("require_lpips"):
        present = importlib.util.find_spec("lpips") is not None
        checks["module:lpips"] = {"present": present}
        if not present:
            errors.append("required LPIPS package is not importable in this interpreter")
        checkpoint = assets.get("lpips_checkpoint")
        if not checkpoint:
            errors.append("assets.lpips_checkpoint is required when require_lpips is set")
        else:
            path = abs_path(checkpoint)
            if not path.is_file():
                errors.append(f"LPIPS checkpoint does not exist: {path}")

    if assets.get("check_disk", False):
        target = abs_path(str(assets.get("disk_path") or (config.get("defaults") or {}).get("output_root") or "."))
        probe = target
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        checks["disk"] = {
            "path": str(probe),
            "free_bytes": free,
            "free_gib": round(free / 1024 ** 3, 2),
        }
        minimum = int(float(assets.get("min_free_gib", 20)) * 1024 ** 3)
        if free < minimum:
            errors.append(
                f"disk headroom too small at {probe}: {free / 1024 ** 3:.2f} GiB "
                f"< {assets.get('min_free_gib', 20)} GiB"
            )

    if assets.get("check_gpu", False):
        try:
            import torch

            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            devices = []
            for index in range(count):
                free, total = torch.cuda.mem_get_info(index)
                devices.append(
                    {
                        "index": index,
                        "free_bytes": int(free),
                        "total_bytes": int(total),
                        "free_gib": round(free / 1024 ** 3, 2),
                    }
                )
            checks["gpu"] = {"count": count, "devices": devices}
            minimum = float(assets.get("min_free_gpu_gib", 0))
            if count == 0 and minimum > 0:
                errors.append("no CUDA device visible for a GPU-required run")
            elif minimum > 0 and max((d["free_gib"] for d in devices), default=0) < minimum:
                errors.append(
                    f"no GPU has >= {minimum} GiB free; see checks.gpu.devices"
                )
        except Exception as exc:
            checks["gpu"] = {"error": f"{type(exc).__name__}: {exc}"}
            if float(assets.get("min_free_gpu_gib", 0)) > 0:
                errors.append(f"GPU probe failed: {exc}")

    return {"enabled": True, "ok": not errors, "errors": errors, "checks": checks}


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

            if stage_type == "sft":
                raw_gpus = spec.get(
                    "deepspeed_gpus", defaults.get("sft_deepspeed_gpus")
                )
                if raw_gpus not in (None, "", 0, "0", False):
                    try:
                        gpus = int(raw_gpus)
                    except (TypeError, ValueError):
                        stage_errors.append(
                            f"{stage_key}: invalid deepspeed_gpus {raw_gpus!r}"
                        )
                        gpus = 0
                    if gpus < 1 and not any(
                        "invalid deepspeed_gpus" in item for item in stage_errors
                    ):
                        stage_errors.append(
                            f"{stage_key}: deepspeed_gpus must be >= 1, got {gpus}"
                        )
                    if gpus > 0:
                        raw_config = spec.get(
                            "deepspeed_config",
                            defaults.get("sft_deepspeed_config"),
                        )
                        if not raw_config:
                            stage_errors.append(
                                f"{stage_key}: deepspeed_gpus requires deepspeed_config"
                            )
                        elif check_paths:
                            ds_config_path = _abs_path(root, raw_config)
                            if not Path(ds_config_path).is_file():
                                stage_errors.append(
                                    f"{stage_key}.deepspeed_config path does not exist: "
                                    f"{ds_config_path}"
                                )
                        args = spec.get("args") or {}
                        if "deepspeed_config" in args:
                            stage_errors.append(
                                f"{stage_key}: args.deepspeed_config is not allowed; "
                                "use top-level deepspeed_config"
                            )
                        try:
                            global_accum = int(args.get("gradient_accumulation", 8))
                        except (TypeError, ValueError):
                            global_accum = 0
                        if (
                            global_accum < gpus
                            or global_accum % gpus != 0
                        ):
                            stage_errors.append(
                                f"{stage_key}: gradient_accumulation={global_accum} "
                                f"must be a positive multiple of deepspeed_gpus={gpus}"
                            )

            if stage_type == "compare_arms":
                arms = spec.get("arms") or []
                if not arms:
                    stage_errors.append(f"{stage_key} compare_arms requires arms")
                for arm_index, arm in enumerate(arms):
                    if not isinstance(arm, Mapping):
                        stage_errors.append(
                            f"{stage_key}.arms[{arm_index}] must be an object"
                        )
                        continue
                    if not str(arm.get("name", "")).strip():
                        stage_errors.append(
                            f"{stage_key}.arms[{arm_index}] is missing name"
                        )
                    source = arm.get("source")
                    if source is None:
                        if check_paths and arm.get("path") is not None:
                            arm_path = _abs_path(root, arm["path"])
                            if not Path(arm_path).is_file():
                                stage_errors.append(
                                    f"{stage_key}.arms[{arm_index}] file does not exist: {arm_path}"
                                )
                        continue
                    target_key = f"r{round_index}_{source}"
                    if target_key not in keys:
                        stage_errors.append(
                            f"{stage_key}.arms[{arm_index}] references unknown eval stage {target_key}"
                        )
                    elif str(keys[target_key][1].get("type", "")) != "eval":
                        stage_errors.append(
                            f"{stage_key}.arms[{arm_index}] source {target_key} is not an eval stage"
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
                    if Path(path).exists():
                        continue
                    if (
                        stage_type in {"build_trajectory", "build_sft"}
                        and key == "dataset_root"
                    ):
                        parent = Path(path).parent
                        while not parent.exists() and parent != parent.parent:
                            parent = parent.parent
                        if not os.access(parent, os.W_OK):
                            stage_errors.append(
                                f"{stage_key}.{key} output parent is not writable: {parent}"
                            )
                        continue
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

    asset_report = {"enabled": False, "ok": True, "errors": [], "checks": {}}
    if check_paths:
        asset_report = _check_assets(config, root)
        errors.extend(asset_report["errors"])

    return {
        "ready": not errors,
        "errors": errors,
        "warnings": warnings,
        "stage_count": len(stage_report),
        "stages": stage_report,
        "assets": asset_report,
    }
