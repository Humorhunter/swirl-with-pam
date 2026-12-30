#!/usr/bin/env python3
"""Config-driven, resumable multi-stage experiment pipeline for SWIRL trajectory tasks."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _path in (REPO_ROOT, SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiment_pipeline.common import ConfigError, atomic_write_json, expand_env, read_json, sanitize_metrics
from experiment_pipeline.preflight import preflight_pipeline
from experiment_pipeline.stage import StageRunner, code_fingerprint
from experiment_pipeline.tracking import tracking_env

DEFAULT_PLACEHOLDER = re.compile(r"\$\{([a-z_][a-z0-9_]*)\}")
TEST_SPLITS = {"id_test", "ood_test"}


@dataclass
class PipelineContext:
    repo_root: Path
    config: Mapping[str, Any]
    defaults: Mapping[str, Any]
    output_root: Path
    round_index: int
    stage_specs: Mapping[str, Mapping[str, Any]]
    tracking_mode_override: Optional[str] = None


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--tracking-mode", choices=["auto", "online", "local", "offline", "disabled"], default=None)
    parser.add_argument("--experiment-root", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="validate config and resource readiness without running stages")
    parser.add_argument("--preflight-json", type=Path, default=None, help="optional path for the preflight report")
    parser.add_argument("--skip-path-checks", action="store_true", help="with --preflight, validate dependencies only")
    return parser.parse_args(argv)


def _expand_defaults(value: Any, defaults: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match) -> str:
            key = match.group(1)
            if key not in defaults:
                return match.group(0)
            return str(defaults[key])

        return DEFAULT_PLACEHOLDER.sub(replace, value)
    if isinstance(value, list):
        return [_expand_defaults(item, defaults) for item in value]
    if isinstance(value, dict):
        return {
            key: _expand_defaults(item, defaults)
            for key, item in value.items()
        }
    return value


def load_config(path: str | Path) -> Dict[str, Any]:
    raw = read_json(path)
    raw_defaults = raw.get("defaults") or {}
    defaults = {
        key: expand_env(value, strict=True)
        for key, value in raw_defaults.items()
    }
    resolved = _expand_defaults(raw, defaults)
    config = expand_env(resolved, strict=True)
    config["defaults"] = config.get("defaults") or defaults
    if "rounds" in config:
        rounds = config["rounds"]
        if not isinstance(rounds, list) or not rounds:
            raise ConfigError("'rounds' must be a non-empty list of stage lists")
        for index, stages in enumerate(rounds):
            if not isinstance(stages, list):
                raise ConfigError(f"rounds[{index}] must be a list of stages")
    elif "pipeline" in config:
        config["rounds"] = [config["pipeline"]]
    else:
        raise ConfigError("config requires 'pipeline' or 'rounds'")
    if not config.get("defaults", {}).get("output_root"):
        raise ConfigError("defaults.output_root is required")
    return config


def _abs_path(repo_root: Path, value: str | Path) -> str:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return os.path.abspath(str(path))


def _find_stage_spec(
    ctx: PipelineContext,
    name: str,
    round_index: Optional[int] = None,
) -> tuple[str, Mapping[str, Any], int]:
    selected_round = ctx.round_index if round_index is None else int(round_index)
    key = f"r{selected_round}_{name}"
    if key in ctx.stage_specs:
        return key, ctx.stage_specs[key], selected_round
    matches = [
        (stage_key, spec, index)
        for index, stages in enumerate(ctx.config["rounds"])
        for stage_key, spec in ctx.stage_specs.items()
        if stage_key == f"r{index}_{name}"
    ]
    if matches:
        return matches[-1]
    raise ConfigError(
        f"checkpoint references unknown stage {name!r} in round {selected_round}"
    )


def _stage_output_dir(ctx: PipelineContext, stage_key: str, spec: Mapping[str, Any]) -> str:
    if spec.get("output_dir"):
        return _abs_path(ctx.repo_root, spec["output_dir"])
    return _abs_path(ctx.repo_root, ctx.output_root / "checkpoints" / stage_key)


def stage_checkpoint_path(
    ctx: PipelineContext,
    name: str,
    *,
    round_index: Optional[int] = None,
    phase: Optional[str] = None,
    iteration: Optional[int] = None,
) -> str:
    stage_key, spec, _ = _find_stage_spec(ctx, name, round_index)
    stage_type = str(spec.get("type", ""))
    if stage_type == "sft":
        return os.path.join(_stage_output_dir(ctx, stage_key, spec), "final")
    if stage_type in {"train_fdm", "train_idm", "train_pam"}:
        return _stage_output_dir(ctx, stage_key, spec)
    if stage_type == "train_three_body":
        if phase is None:
            raise ConfigError("three_body checkpoint requires phase")
        if phase not in {"fdm", "idm", "pam"}:
            raise ConfigError(f"invalid three_body phase: {phase}")
        iterations = int(
            (spec.get("args") or {}).get("num_iterations", 1)
        )
        rel_iteration = iterations - 1 if iteration is None or iteration < 0 else int(iteration)
        if rel_iteration < 0:
            raise ConfigError("three_body iteration must resolve to >= 0")
        return os.path.join(
            _stage_output_dir(ctx, stage_key, spec),
            f"{phase}_iter{rel_iteration}",
            "final",
        )
    raise ConfigError(f"stage {stage_key} does not produce a checkpoint")


def resolve_checkpoint(
    spec: Any,
    ctx: PipelineContext,
    *,
    round_index: Optional[int] = None,
) -> str:
    selected_round = ctx.round_index if round_index is None else int(round_index)
    if spec is None:
        spec = "initial"
    if isinstance(spec, str):
        if spec == "initial":
            return _abs_path(ctx.repo_root, ctx.defaults["model_path"])
        return _abs_path(ctx.repo_root, spec)
    if not isinstance(spec, Mapping):
        raise ConfigError(f"invalid checkpoint specification: {spec!r}")
    source = str(spec.get("source", ""))
    if source == "initial":
        return _abs_path(ctx.repo_root, ctx.defaults["model_path"])
    if source in {"stage", "standalone"}:
        name = spec.get("name")
        if not name:
            raise ConfigError(f"{source} checkpoint requires a stage name")
        return stage_checkpoint_path(
            ctx,
            name,
            round_index=spec.get("round", selected_round),
        )
    if source == "three_body":
        name = spec.get("name")
        if not name:
            raise ConfigError("three_body checkpoint requires a stage name")
        return stage_checkpoint_path(
            ctx,
            name,
            round_index=spec.get("round", selected_round),
            phase=spec.get("phase"),
            iteration=spec.get("iteration"),
        )
    raise ConfigError(f"unknown checkpoint source: {source!r}")


def _resolve_path_list(ctx: PipelineContext, values: Any) -> List[str]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise ConfigError(f"expected path or list of paths, got {values!r}")
    return [_abs_path(ctx.repo_root, value) for value in values]


def _append_mapping(command: List[str], values: Mapping[str, Any]):
    for key, value in values.items():
        if value is None:
            continue
        flag = f"--{key}"
        if isinstance(value, bool):
            command.extend([flag, "True" if value else "False"])
        elif isinstance(value, (list, tuple)):
            command.append(flag)
            command.extend(str(item) for item in value)
        else:
            command.extend([flag, str(value)])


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


def _prepared(
    *,
    description: str,
    command: List[str],
    env: Mapping[str, str],
    artifacts: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "description": description,
        "command": [str(part) for part in command],
        "env": dict(env),
        "artifacts": dict(artifacts),
        "metadata": dict(metadata or {}),
    }


def _prepare_eval_output(
    ctx: PipelineContext,
    stage_key: str,
    spec: Mapping[str, Any],
) -> tuple[Path, Path]:
    if spec.get("output"):
        output = Path(_abs_path(ctx.repo_root, spec["output"]))
    else:
        output = ctx.output_root / "evaluations" / stage_key / f"{stage_key}.json"
    return output.parent, output


def _tracking_env_for_stage(
    ctx: PipelineContext,
    stage_key: str,
    stage_type: str,
    stage_dir: Path,
) -> Dict[str, str]:
    tracking = dict(ctx.defaults.get("tracking") or {})
    mode = ctx.tracking_mode_override or str(tracking.get("mode", "auto"))
    project = str(tracking.get("project", ctx.config.get("name", "swirl-pam")))
    group = str(tracking.get("group", ctx.config.get("name", "swirl-pam")))
    tags = list(tracking.get("tags") or []) + [stage_type]
    return tracking_env(
        project=project,
        mode=mode,
        run_name=f"{ctx.config.get('name', 'exp')}-{stage_key}",
        group=group,
        tags=tags,
        log_dir=stage_dir / "tracking",
        job_type=stage_type,
    )


def prepare_stage(
    ctx: PipelineContext,
    stage_key: str,
    spec: Mapping[str, Any],
    stage_dir: Path,
) -> Dict[str, Any]:
    stage_type = str(spec.get("type", ""))
    python = str(ctx.defaults.get("python") or sys.executable)
    dataset_root = _abs_path(ctx.repo_root, ctx.defaults.get("dataset_root", ""))
    raw_dataset_root = _abs_path(
        ctx.repo_root,
        ctx.defaults.get("raw_dataset_root") or ctx.defaults.get("dataset_root", ""),
    )
    tokenized_root = _abs_path(ctx.repo_root, f"{dataset_root}/tokenized")
    model_path = _abs_path(ctx.repo_root, ctx.defaults["model_path"])
    tokenizer_path = _abs_path(
        ctx.repo_root, spec.get("tokenizer_path") or model_path
    )
    env = _tracking_env_for_stage(ctx, stage_key, stage_type, stage_dir)
    context_len = int(spec.get("context_len", ctx.defaults.get("context_len", 3)))
    gen_len = int(spec.get("gen_len", ctx.defaults.get("gen_len", 2)))

    if stage_type == "audit_data":
        output = stage_dir / "data_audit.json"
        csv_path = stage_dir / "data_audit.csv"
        command = [
            python,
            "scripts/audit_data.py",
            "--dataset_root",
            dataset_root,
            "--raw_dataset_root",
            raw_dataset_root,
            "--tokenized_root",
            tokenized_root,
            "--mode",
            str(spec.get("mode", "all")),
            "--tokenizer_path",
            tokenizer_path,
            "--context_len",
            str(context_len),
            "--gen_len",
            str(gen_len),
            "--output",
            str(output),
            "--csv",
            str(csv_path),
            "--require_splits",
            *[str(x) for x in spec.get("require_splits", ["train", "val"])],
        ]
        if spec.get("max_samples_per_dataset") is not None:
            command.extend(
                ["--max_samples_per_dataset", str(spec["max_samples_per_dataset"])]
            )
        if spec.get("no_sft"):
            command.append("--no_sft")
        return _prepared(
            description="Audit raw and tokenized trajectory datasets",
            command=command,
            env=env,
            artifacts={"report": str(output), "csv": str(csv_path)},
        )

    if stage_type == "build_trajectory":
        command = [
            python,
            "scripts/build_trajectory_data.py",
            "--dataset_root",
            raw_dataset_root,
            "--output_root",
            dataset_root,
            "--tokenizer_path",
            tokenizer_path,
            "--context_len",
            str(context_len),
            "--gen_len",
            str(gen_len),
        ]
        if spec.get("limit") is not None:
            command.extend(["--limit", str(spec["limit"])])
        return _prepared(
            description="Build canonical tokenized FDM/IDM/PAM trajectory datasets",
            command=command,
            env=env,
            artifacts={},
        )

    if stage_type == "build_sft":
        splits = [str(x) for x in spec.get("splits", ["train", "val"])]
        if set(splits) & TEST_SPLITS:
            raise ConfigError("build_sft refuses held-out test splits")
        command = [
            python,
            "scripts/build_sft_data.py",
            "--dataset_root",
            dataset_root,
            "--output_root",
            dataset_root,
            "--tokenizer_path",
            tokenizer_path,
            "--splits",
            *splits,
        ]
        if spec.get("tasks"):
            command.extend(["--tasks", *[str(x) for x in spec["tasks"]]])
        if spec.get("max_samples_per_split") is not None:
            command.extend(
                ["--max_samples_per_split", str(spec["max_samples_per_split"])]
            )
        artifacts = {
            "train": str(Path(dataset_root) / "tokenized" / "trajectory_sft" / "train" / "hf_dataset"),
            "val": str(Path(dataset_root) / "tokenized" / "trajectory_sft" / "val" / "hf_dataset"),
        }
        return _prepared(
            description="Build task-correct SFT datasets from train/val",
            command=command,
            env=env,
            artifacts=artifacts,
        )

    if stage_type == "sft":
        output_dir = _stage_output_dir(ctx, stage_key, spec)
        default_sft_name = (
            f"trajectory_sft_{spec['task']}" if spec.get("task") else "trajectory_sft"
        )
        data_path = _abs_path(
            ctx.repo_root,
            spec.get("data_path", f"{dataset_root}/tokenized/{default_sft_name}"),
        )
        checkpoint = resolve_checkpoint(spec.get("model_path", "initial"), ctx)
        train_args = dict(spec.get("args") or {})
        if "deepspeed_config" in train_args:
            raise ConfigError(
                "sft stage must set top-level deepspeed_config, not args.deepspeed_config"
            )
        raw_gpus = spec.get(
            "deepspeed_gpus", ctx.defaults.get("sft_deepspeed_gpus")
        )
        deepspeed_gpus = 0
        if raw_gpus not in (None, "", 0, "0", False):
            try:
                deepspeed_gpus = int(raw_gpus)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"{stage_key}: invalid deepspeed_gpus {raw_gpus!r}"
                ) from exc
            if deepspeed_gpus < 1:
                raise ConfigError(
                    f"{stage_key}: deepspeed_gpus must be >= 1, got {deepspeed_gpus}"
                )
        deepspeed_config = None
        per_rank_accum = None
        if deepspeed_gpus:
            raw_ds_config = spec.get(
                "deepspeed_config", ctx.defaults.get("sft_deepspeed_config")
            )
            if not raw_ds_config:
                raise ConfigError(
                    f"{stage_key}: deepspeed_gpus requires deepspeed_config"
                )
            deepspeed_config = _abs_path(ctx.repo_root, raw_ds_config)
            global_accum = int(train_args.get("gradient_accumulation", 8))
            if global_accum < deepspeed_gpus or global_accum % deepspeed_gpus != 0:
                raise ConfigError(
                    f"{stage_key}: global gradient_accumulation={global_accum} "
                    f"must be a positive multiple of deepspeed_gpus={deepspeed_gpus}"
                )
            per_rank_accum = global_accum // deepspeed_gpus
            train_args["gradient_accumulation"] = per_rank_accum
            command = [
                python,
                "-m",
                "deepspeed.launcher.runner",
                "--num_gpus",
                str(deepspeed_gpus),
                "scripts/sft_trajectory.py",
                "--model_path",
                checkpoint,
                "--data_path",
                data_path,
                "--output_dir",
                output_dir,
                "--run_name",
                stage_key,
                "--deepspeed_config",
                deepspeed_config,
            ]
        else:
            command = [
                python,
                "scripts/sft_trajectory.py",
                "--model_path",
                checkpoint,
                "--data_path",
                data_path,
                "--output_dir",
                output_dir,
                "--run_name",
                stage_key,
            ]
        _append_mapping(command, train_args)
        if "seed" in spec and "seed" not in (spec.get("args") or {}):
            command.extend(["--seed", str(spec["seed"])])
        metadata = (
            {
                "deepspeed_gpus": deepspeed_gpus,
                "deepspeed_config": deepspeed_config,
                "gradient_accumulation_per_rank": per_rank_accum,
                "global_effective_batch": int(train_args.get("batch_size", 1))
                * int(train_args.get("gradient_accumulation", 8))
                * deepspeed_gpus,
            }
            if deepspeed_config
            else {}
        )
        return _prepared(
            description="Supervised trajectory fine-tuning",
            command=command,
            env=env,
            artifacts={"checkpoint": str(Path(output_dir) / "final")},
            metadata=metadata,
        )

    if stage_type == "audit_reward":
        output_dir = _stage_output_dir(ctx, stage_key, spec)
        output = Path(output_dir) / "reward_audit.json"
        reward_path = resolve_checkpoint(spec.get("reward_model_path"), ctx)
        command = [
            python,
            "scripts/audit_reward.py",
            "--dataset_path",
            _abs_path(
                ctx.repo_root,
                spec.get(
                    "dataset_path",
                    f"{dataset_root}/tokenized/trajectory_pam/val/hf_dataset",
                ),
            ),
            "--reward_model_path",
            reward_path,
            "--tokenizer_path",
            tokenizer_path,
            "--output_dir",
            output_dir,
            "--output",
            str(output),
            "--max_samples",
            str(spec.get("max_samples", 64)),
            "--batch_size",
            str(spec.get("batch_size", 1)),
            "--seed",
            str(spec.get("seed", 42)),
            "--bootstrap",
            str(spec.get("bootstrap", 1000)),
            "--device",
            str(spec.get("device", "auto")),
            "--frame_token_length",
            str(spec.get("frame_token_length", 1024)),
        ]
        if spec.get("policy_model_path") is not None:
            command.extend(
                [
                    "--policy_model_path",
                    resolve_checkpoint(spec["policy_model_path"], ctx),
                ]
            )
        if spec.get("ref_model_path") is not None:
            command.extend(
                [
                    "--ref_model_path",
                    resolve_checkpoint(spec["ref_model_path"], ctx),
                ]
            )
        if spec.get("allow_failure"):
            command.append("--allow_failure")
        return _prepared(
            description="Audit frozen FDM reward ranking and role separation",
            command=command,
            env=env,
            artifacts={"summary": str(output)},
        )

    if stage_type in {"train_fdm", "train_idm", "train_pam"}:
        task = stage_type[len("train_"):]
        scripts = {
            "fdm": "src/grpo/train_grpo.py",
            "idm": "src/grpo_idp/train_grpo.py",
            "pam": "src/grpo_pam/train_grpo.py",
        }
        output_dir = _stage_output_dir(ctx, stage_key, spec)
        policy = resolve_checkpoint(spec.get("model_path", "initial"), ctx)
        reward = resolve_checkpoint(spec.get("reward_model_path", "initial"), ctx)
        ref = resolve_checkpoint(spec.get("ref_model_path", "initial"), ctx)
        allow_self_reward = bool(spec.get("allow_self_reward", False))
        if reward == policy and not allow_self_reward:
            raise ConfigError(
                f"{stage_key}: reward checkpoint must differ from policy checkpoint"
            )
        if task == "pam" and reward == ref:
            raise ConfigError(
                f"{stage_key}: PAM reward checkpoint must differ from KL reference"
            )
        dataset_paths = _resolve_path_list(
            ctx,
            spec.get(
                "dataset_paths",
                [f"{dataset_root}/tokenized/trajectory_{task}/train/hf_dataset"],
            ),
        )
        command = [
            python,
            scripts[task],
            "--model_name_or_path",
            policy,
            "--dataset_paths",
            *dataset_paths,
            "--output_dir",
            output_dir,
            "--reward_model_path",
            reward,
            "--ref_model_path",
            ref,
            "--allow_self_reward",
            "True" if allow_self_reward else "False",
            "--report_to",
            "none",
        ]
        if spec.get("eval_dataset_path"):
            command.extend(
                [
                    "--eval_dataset_path",
                    _abs_path(ctx.repo_root, spec["eval_dataset_path"]),
                ]
            )
        if task == "pam" and spec.get("idp_reward_model_path") is not None:
            command.extend(
                [
                    "--idp_reward_model_path",
                    resolve_checkpoint(spec["idp_reward_model_path"], ctx),
                ]
            )
        train_args = dict(spec.get("args") or {})
        if task == "fdm" and "gen_len" not in train_args:
            train_args["gen_len"] = gen_len
        _append_mapping(command, train_args)
        return _prepared(
            description=f"Standalone {task.upper()} GRPO training",
            command=command,
            env=env,
            artifacts={"checkpoint": output_dir},
        )

    if stage_type == "train_three_body":
        output_dir = _stage_output_dir(ctx, stage_key, spec)
        base_model = resolve_checkpoint(spec.get("model_path", "initial"), ctx)
        command = [
            python,
            "src/grpo/three_body_train.py",
            "--base_model_path",
            base_model,
            "--output_dir",
            output_dir,
            "--fdm_dataset_paths",
            _abs_path(
                ctx.repo_root,
                spec.get(
                    "fdm_dataset_path",
                    f"{dataset_root}/tokenized/trajectory_fdm/train/hf_dataset",
                ),
            ),
            "--idm_dataset_paths",
            _abs_path(
                ctx.repo_root,
                spec.get(
                    "idm_dataset_path",
                    f"{dataset_root}/tokenized/trajectory_idm/train/hf_dataset",
                ),
            ),
            "--pam_dataset_paths",
            _abs_path(
                ctx.repo_root,
                spec.get(
                    "pam_dataset_path",
                    f"{dataset_root}/tokenized/trajectory_pam/train/hf_dataset",
                ),
            ),
        ]
        for key in ("fdm_checkpoint", "idm_checkpoint", "pam_checkpoint"):
            if spec.get(key) is not None:
                command.extend([f"--{key}", resolve_checkpoint(spec[key], ctx)])
        if spec.get("eval_dataset_path"):
            command.extend(
                [
                    "--eval_dataset_path",
                    _abs_path(ctx.repo_root, spec["eval_dataset_path"]),
                ]
            )
        args = dict(spec.get("args") or {})
        _append_mapping(command, args)
        iterations = int(args.get("num_iterations", 1))
        arm = str(args.get("arm", "full"))
        phases_by_arm = {
            "two_body": ("fdm", "idm"),
            "no_pam_reward": ("fdm", "idm", "pam"),
            "full": ("fdm", "idm", "pam"),
        }
        phases = phases_by_arm.get(arm, ("fdm", "idm", "pam"))
        artifacts = {}
        for phase in phases:
            artifacts[f"{phase}_last"] = str(
                Path(output_dir) / f"{phase}_iter{iterations - 1}" / "final"
            )
        return _prepared(
            description="Three-body alternating GRPO training",
            command=command,
            env=env,
            artifacts=artifacts,
        )

    if stage_type == "eval":
        _, output = _prepare_eval_output(ctx, stage_key, spec)
        task = str(spec.get("task", "fdm"))
        command = [
            python,
            "scripts/evaluate_trajectory.py",
            "--model_path",
            resolve_checkpoint(spec.get("model_path", "initial"), ctx),
            "--data_path",
            _abs_path(
                ctx.repo_root,
                spec.get(
                    "data_path",
                    f"{dataset_root}/tokenized/trajectory_{task}/val/hf_dataset",
                ),
            ),
            "--task",
            task,
            "--output",
            str(output),
            "--gen_len",
            str(gen_len),
            "--mode",
            str(spec.get("mode", "teacher_forced")),
            "--enable_tracking",
            "--tracking_project",
            str((ctx.defaults.get("tracking") or {}).get("project", "swirl-trajectory-eval")),
            "--run_name",
            stage_key,
        ]
        if spec.get("max_samples") is not None:
            command.extend(["--max_samples", str(spec["max_samples"])])
        if spec.get("pam_model_path") is not None:
            command.extend(
                [
                    "--pam_model_path",
                    resolve_checkpoint(spec["pam_model_path"], ctx),
                ]
            )
        if spec.get("plan_mode") is not None:
            command.extend(["--plan_mode", str(spec["plan_mode"])])
        if spec.get("plan_variant") is not None:
            command.extend(["--plan_variant", str(spec["plan_variant"])])
        if spec.get("plan_bank_path") is not None:
            command.extend(
                ["--plan_bank_path", _abs_path(ctx.repo_root, spec["plan_bank_path"])]
            )
        for key, flag in (
            ("generation_seeds", "--generation_seeds"),
            ("temperature", "--temperature"),
            ("top_p", "--top_p"),
            ("top_k", "--top_k"),
            ("seed", "--seed"),
            ("motion_mask_config", "--motion_mask_config"),
        ):
            value = spec.get(key, ctx.defaults.get(key))
            if value is not None:
                command.extend([flag, str(value)])
        assets = ctx.config.get("assets") or {}
        vq_config = spec.get("vq_vae_config_path", assets.get("vq_vae_config_path"))
        vq_checkpoint = spec.get(
            "vq_vae_checkpoint_path", assets.get("vq_vae_checkpoint_path")
        )
        if vq_config and task == "fdm":
            command.extend(["--vq_vae_config_path", str(vq_config)])
        if vq_checkpoint and task == "fdm":
            command.extend(["--vq_vae_checkpoint_path", str(vq_checkpoint)])
        lpips_checkpoint = spec.get("lpips_checkpoint", assets.get("lpips_checkpoint"))
        if lpips_checkpoint and task == "fdm":
            command.extend(["--lpips_checkpoint", str(lpips_checkpoint)])
        if (
            task == "fdm"
            and (spec.get("require_lpips", assets.get("require_lpips")))
        ):
            command.append("--require_lpips")
        _append_mapping(command, spec.get("args") or {})
        return _prepared(
            description=f"Evaluate {task.upper()} checkpoint",
            command=command,
            env=env,
            artifacts={"metrics": str(output)},
        )

    if stage_type == "compare_arms":
        output_dir = Path(
            _abs_path(
                ctx.repo_root,
                spec.get("output_dir", ctx.output_root / "gates" / stage_key),
            )
        )
        arms = spec.get("arms") or []
        if not arms:
            raise ConfigError(f"{stage_key}: compare_arms requires arms")
        command = [
            python,
            "scripts/compare_arms.py",
            "--output_dir",
            str(output_dir),
        ]
        for index, arm in enumerate(arms):
            if not isinstance(arm, Mapping):
                raise ConfigError(f"{stage_key}: arm {index} must be an object")
            arm_name = str(arm.get("name", "")).strip()
            if not arm_name:
                raise ConfigError(f"{stage_key}: arm {index} is missing name")
            seed = arm.get("seed")
            label = f"{arm_name}@{seed}" if seed is not None else arm_name
            if arm.get("path") is not None:
                arm_path = _abs_path(ctx.repo_root, arm["path"])
            elif arm.get("source") is not None:
                source_key, source_stage, _ = _find_stage_spec(
                    ctx, str(arm["source"]), ctx.round_index
                )
                if str(source_stage.get("type", "")) != "eval":
                    raise ConfigError(
                        f"{stage_key}: arm {arm_name} source {source_key} is not an eval stage"
                    )
                _, arm_output = _prepare_eval_output(
                    ctx, source_key, source_stage
                )
                arm_path = str(arm_output)
            else:
                raise ConfigError(
                    f"{stage_key}: arm {arm_name} requires path or source"
                )
            command.extend(["--arm", f"{label}={arm_path}"])
        for key, value in dict(spec.get("args") or {}).items():
            flag = f"--{key}"
            if isinstance(value, bool):
                if value:
                    command.append(flag)
                continue
            if value is not None:
                command.extend([flag, str(value)])
        return _prepared(
            description="Compute paired arm contrasts and H1-H4 gates",
            command=command,
            env=env,
            artifacts={
                "gate_json": str(output_dir / "gate_report.json"),
                "gate_markdown": str(output_dir / "gate_report.md"),
                "gate_csv": str(output_dir / "gate_summary.csv"),
            },
        )

    if stage_type == "aggregate":
        output_dir = ctx.output_root / "evaluations" / stage_key
        csv_output = Path(
            _abs_path(
                ctx.repo_root,
                spec.get("output", output_dir / "aggregate_eval.csv"),
            )
        )
        json_output = Path(
            _abs_path(
                ctx.repo_root,
                spec.get("output_json", output_dir / "aggregate_eval.json"),
            )
        )
        inputs = []
        for input_spec in spec.get("inputs") or []:
            if isinstance(input_spec, str) and not any(
                sep in input_spec for sep in ("/", "\\")
            ):
                try:
                    input_key, input_stage, _ = _find_stage_spec(
                        ctx, input_spec, ctx.round_index
                    )
                except ConfigError:
                    input_key = None
                    input_stage = None
                if input_stage is not None and input_stage.get("type") == "eval":
                    _, eval_output = _prepare_eval_output(
                        ctx, input_key, input_stage
                    )
                    inputs.append(str(eval_output))
                    continue
            inputs.append(_abs_path(ctx.repo_root, input_spec))
        if not inputs:
            raise ConfigError(f"{stage_key}: aggregate requires at least one input")
        command = [
            python,
            "scripts/aggregate_eval.py",
            *inputs,
            "--output",
            str(csv_output),
            "--output_json",
            str(json_output),
            "--bootstrap_samples",
            str(spec.get("bootstrap_samples", 1000)),
            "--bootstrap_seed",
            str(spec.get("bootstrap_seed", 42)),
        ]
        return _prepared(
            description="Aggregate evaluation metrics with cluster-bootstrap CIs",
            command=command,
            env=env,
            artifacts={"csv": str(csv_output), "json": str(json_output)},
        )

    raise ConfigError(f"unknown stage type: {stage_type!r}")


def _stage_script_paths(
    ctx: PipelineContext,
    spec: Mapping[str, Any],
) -> List[str]:
    scripts_by_type = {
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
    paths = list(spec.get("code_paths") or scripts_by_type.get(str(spec.get("type", "")), []))
    if str(spec.get("type", "")) == "sft":
        raw_ds_config = spec.get(
            "deepspeed_config", ctx.defaults.get("sft_deepspeed_config")
        )
        if raw_ds_config:
            ds_path = Path(_abs_path(ctx.repo_root, raw_ds_config))
            try:
                paths.append(str(ds_path.relative_to(ctx.repo_root)))
            except ValueError:
                paths.append(str(ds_path))
    paths.extend(
        [
            "src/experiment_pipeline/common.py",
            "src/experiment_pipeline/stage.py",
            "src/experiment_pipeline/tracking.py",
        ]
    )
    return sorted(set(paths))


def iter_stages(config: Mapping[str, Any]):
    for round_index, stages in enumerate(config["rounds"]):
        seen = set()
        for spec in stages:
            name = str(spec.get("name", ""))
            if not name:
                raise ConfigError(f"stage in round {round_index} is missing name")
            if name in seen:
                raise ConfigError(
                    f"duplicate stage name {name!r} in round {round_index}"
                )
            seen.add(name)
            yield round_index, name, spec


def validate_test_split_usage(config: Mapping[str, Any], allow_test: bool):
    if allow_test:
        return
    for round_index, name, spec in iter_stages(config):
        if _contains_test_split(spec):
            raise ConfigError(
                f"round {round_index} stage {name!r} references held-out "
                f"id_test/ood_test; pass --allow-test to allow final test evaluation"
            )


def run_pipeline(
    config: Mapping[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    force: bool = False,
    allow_test: bool = False,
    only: Optional[Sequence[str]] = None,
    tracking_mode: Optional[str] = None,
    experiment_root: Optional[str | Path] = None,
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    if "rounds" not in config:
        config = {**config, "rounds": [list(config.get("pipeline") or [])]}
    validate_test_split_usage(config, allow_test)
    defaults = dict(config["defaults"])
    output_root = _abs_path(
        repo_root,
        experiment_root if experiment_root is not None else defaults["output_root"],
    )
    output_root_path = Path(output_root)
    stage_specs = {
        f"r{round_index}_{name}": spec
        for round_index, name, spec in iter_stages(config)
    }
    only_set = set(only) if only else None
    results: List[Dict[str, Any]] = []

    for round_index, name, spec in iter_stages(config):
        stage_key = f"r{round_index}_{name}"
        if only_set is not None and name not in only_set and stage_key not in only_set:
            continue
        ctx = PipelineContext(
            repo_root=repo_root,
            config=config,
            defaults=defaults,
            output_root=output_root_path,
            round_index=round_index,
            stage_specs=stage_specs,
            tracking_mode_override=tracking_mode,
        )
        stage_type = str(spec.get("type", ""))
        runner = StageRunner(
            output_root_path,
            stage_key,
            {
                "stage": spec,
                "defaults": defaults,
                "experiment": config.get("name"),
                "code": code_fingerprint(repo_root, _stage_script_paths(ctx, spec)),
            },
            force=force,
            dry_run=dry_run,
        )
        prepared = prepare_stage(ctx, stage_key, spec, runner.stage_dir)

        def action(stage_dir: Path, prepared=prepared):
            from experiment_pipeline.common import run_command

            command_result = run_command(
                prepared["command"],
                cwd=repo_root,
                env=prepared["env"],
                log_path=stage_dir / "run.log",
                echo=not quiet,
            )
            if not command_result["ok"]:
                raise RuntimeError(
                    f"stage {stage_key} command failed with return code "
                    f"{command_result['returncode']}; log: {command_result['log_path']}"
                )
            return {
                "summary": {
                    "command": command_result["command"],
                    "returncode": command_result["returncode"],
                    "duration_sec": command_result["duration_sec"],
                    "log_path": command_result["log_path"],
                    "artifacts": prepared["artifacts"],
                },
                "metrics": sanitize_metrics(
                    {
                        "stage/duration_sec": command_result["duration_sec"],
                        "stage/returncode": command_result["returncode"],
                    }
                ),
                "artifacts": prepared["artifacts"],
            }

        status = runner.run(
            prepared["description"],
            action,
            metadata={
                "command": prepared["command"],
                "artifacts": prepared["artifacts"],
                **prepared["metadata"],
            },
        )
        results.append(status)
        if dry_run:
            print(
                f"[dry-run] {stage_key}: {prepared['description']} :: "
                f"{shlex.join(prepared['command'])}"
            )
        elif status.get("skipped"):
            print(f"[skip] {stage_key} (cached {runner.key})")
        else:
            print(
                f"[ok] {stage_key} ({status.get('duration_sec', 0):.2f}s, "
                f"key={runner.key})"
            )
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
        if args.experiment_root is not None:
            config["defaults"]["output_root"] = str(
                _abs_path(REPO_ROOT, args.experiment_root)
            )
        if args.preflight:
            report = preflight_pipeline(
                config,
                REPO_ROOT,
                allow_test=args.allow_test,
                experiment_root=args.experiment_root,
                check_paths=not args.skip_path_checks,
            )
            if args.preflight_json is not None:
                atomic_write_json(args.preflight_json, report)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["ready"] else 2
        run_pipeline(
            config,
            dry_run=args.dry_run,
            force=args.force,
            allow_test=args.allow_test,
            only=args.only,
            tracking_mode=args.tracking_mode,
            quiet=args.quiet,
        )
        return 0
    except Exception as exc:
        print(f"[run_experiment] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
