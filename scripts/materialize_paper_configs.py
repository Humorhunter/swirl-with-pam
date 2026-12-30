#!/usr/bin/env python3
"""Materialize locked paper-PAM configs from one checked experiment matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = REPO_ROOT / "configs" / "experiments" / "paper_pam_matrix.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "configs" / "experiments"


def _common_defaults(grid: Mapping[str, Any], matrix: Mapping[str, Any]) -> Dict[str, Any]:
    sampling = dict(matrix["sampling"])
    return {
        "dataset_root": f"${{SWIRL_DATASET_ROOT:-outputs/paper_pam/data/{grid['name']}}}",
        "raw_dataset_root": "${SWIRL_RAW_DATASET_ROOT:-/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes}",
        "model_path": "${SWIRL_MODEL_DIR:-/DATA/DATANAS1/wangh/swirl-with-pam/models/Liquid_V1_7B}",
        "python": "${SWIRL_PYTHON:-python}",
        "sft_deepspeed_gpus": "${SWIRL_SFT_GPUS:-8}",
        "sft_deepspeed_config": "${SWIRL_SFT_DEEPSPEED_CONFIG:-src/grpo/ds_config_zero2.json}",
        "context_len": int(grid["context_len"]),
        "gen_len": int(grid["gen_len"]),
        "idp_reward_model_path": "${SWIRL_IDP_REWARD_MODEL_DIR:-/DATA/DATANAS1/wangh/swirl-with-pam/models/swirl_official_idm_iter1}",
        "fdm_reward_model_path": "${SWIRL_FDM_REWARD_MODEL_DIR:-/DATA/DATANAS1/wangh/swirl-with-pam/models/domino_swirl_fdm}",
        "seed": int(matrix["bootstrap_seed"]),
        "generation_seeds": str(matrix["generation_seeds"]),
        "temperature": float(sampling["temperature"]),
        "top_p": float(sampling["top_p"]),
        "top_k": int(sampling["top_k"]),
        "motion_mask_config": "configs/domino_action_free/motion_mask_v1.json",
        "tracking": {
            "project": "${SWIRL_TRACK_PROJECT:-swirl-paper-pam}",
            "mode": "${SWIRL_TRACK_MODE:-disabled}",
            "group": "${SWIRL_TRACK_GROUP:-paper_pam}",
            "tags": ["paper", "pam", "three-body"],
        },
    }


def _assets() -> Dict[str, Any]:
    return {
        "vq_vae_config_path": "${SWIRL_VQ_CONFIG:-/DATA/DATANAS1/wangh/swirl-with-pam/vision_tokenizers/chameleon/vqgan.yaml}",
        "vq_vae_checkpoint_path": "${SWIRL_VQ_CHECKPOINT:-/DATA/DATANAS1/wangh/swirl-with-pam/vision_tokenizers/chameleon/vqgan.ckpt}",
        "require_vq_import": True,
        "require_lpips": True,
        "lpips_checkpoint": "${SWIRL_LPIPS_CHECKPOINT:-outputs/paper_pam/cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth}",
        "lpips_checkpoint_sha256": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        "check_disk": True,
        "min_free_gib": 20,
        "check_gpu": False,
    }


def _stage_sft(task: str, seed: int, sft: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "name": f"sft_{task}_s{seed}",
        "type": "sft",
        "task": task,
        "model_path": "initial",
        "data_path": f"${{dataset_root}}/tokenized/trajectory_sft_{task}",
        "output_dir": f"${{roles_root}}/sft_{task}_s{seed}",
        "seed": int(seed),
        "args": {
            "num_epochs": int(sft["num_epochs"]),
            "batch_size": int(sft["batch_size"]),
            "gradient_accumulation": int(sft["gradient_accumulation"]),
            "lr": float(sft["learning_rate"]),
            "max_length": int(sft["max_length"]),
            "max_steps": int(sft["max_steps"]),
            "log_interval": 10,
            "save_interval": 100,
        },
    }


def _stage_role_eval(task: str, seed: int) -> Dict[str, Any]:
    mode = {
        "fdm": "fdm_rollout",
        "idm": "action_eval",
        "pam": "plan_ranking",
    }[task]
    stage: Dict[str, Any] = {
        "name": f"role_eval_{task}_s{seed}",
        "type": "eval",
        "task": task,
        "mode": mode,
        "model_path": {"source": "stage", "name": f"sft_{task}_s{seed}"},
        "data_path": f"${{dataset_root}}/tokenized/trajectory_{task}/val/hf_dataset",
    }
    if task == "fdm":
        stage["plan_mode"] = "copy"
    return stage


def primary_config(matrix: Mapping[str, Any]) -> Dict[str, Any]:
    grid = dict(matrix["primary_grid"])
    seeds = [int(seed) for seed in matrix["seeds"]]
    defaults = _common_defaults(grid, matrix)
    defaults.update(
        {
            "output_root": "${SWIRL_EXPERIMENT_ROOT:-outputs/paper_pam/runs/c3n2}",
            "roles_root": "${SWIRL_ROLES_ROOT:-outputs/paper_pam/roles/c3n2}",
        }
    )
    stages: List[Dict[str, Any]] = [
        {
            "name": "build_trajectory",
            "type": "build_trajectory",
            "context_len": int(grid["context_len"]),
            "gen_len": int(grid["gen_len"]),
        },
        {
            "name": "build_sft",
            "type": "build_sft",
            "tasks": ["fdm", "idm", "pam"],
            "splits": ["train", "val"],
        },
        {
            "name": "audit_data",
            "type": "audit_data",
            "mode": "all",
            "require_splits": ["train", "val"],
            "max_samples_per_dataset": 200,
        },
        {
            "name": "reward_audit",
            "type": "audit_reward",
            "dataset_path": "${dataset_root}/tokenized/trajectory_pam/val/hf_dataset",
            "reward_model_path": "${fdm_reward_model_path}",
            "policy_model_path": "initial",
            "ref_model_path": "initial",
            "max_samples": 64,
            "batch_size": 1,
            "bootstrap": int(matrix["bootstrap_samples"]),
            "device": "auto",
            "allow_failure": False,
        },
    ]
    for seed in seeds:
        for task in ("fdm", "idm", "pam"):
            stages.append(_stage_sft(task, seed, matrix["sft"]))
            stages.append(_stage_role_eval(task, seed))
    return {
        "name": "paper_pam",
        "matrix_version": int(matrix["version"]),
        "defaults": defaults,
        "assets": _assets(),
        "rounds": [stages],
    }


def grid_config(grid: Mapping[str, Any], matrix: Mapping[str, Any]) -> Dict[str, Any]:
    defaults = _common_defaults(grid, matrix)
    defaults["output_root"] = f"${{SWIRL_EXPERIMENT_ROOT:-outputs/paper_pam/runs/{grid['name']}}}"
    defaults["roles_root"] = f"${{SWIRL_ROLES_ROOT:-outputs/paper_pam/roles/{grid['name']}}}"
    stages = [
        {
            "name": "build_trajectory",
            "type": "build_trajectory",
            "context_len": int(grid["context_len"]),
            "gen_len": int(grid["gen_len"]),
        },
        {
            "name": "build_sft",
            "type": "build_sft",
            "tasks": ["fdm", "idm", "pam"],
            "splits": ["train", "val"],
        },
        {
            "name": "audit_data",
            "type": "audit_data",
            "mode": "all",
            "require_splits": ["train", "val"],
            "max_samples_per_dataset": 200,
        },
    ]
    return {
        "name": f"paper_pam_grid_{grid['name']}",
        "matrix_version": int(matrix["version"]),
        "grid": dict(grid),
        "defaults": defaults,
        "assets": _assets(),
        "rounds": [stages],
    }


def _arm_defaults(matrix: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    grid = matrix["primary_grid"]
    defaults = _common_defaults(grid, matrix)
    arms_default = "${SWIRL_ARMS_ROOT:-outputs/paper_pam/runs/c3n2}"
    defaults.update(
        {
            "roles_root": "${SWIRL_ROLES_ROOT:-outputs/paper_pam/roles/c3n2}",
            "arms_root": arms_default,
        }
    )
    defaults["output_root"] = f"{arms_default}/{arm}"
    return defaults


def _three_body_ref(stage_name: str, phase: str) -> Dict[str, Any]:
    return {"source": "three_body", "name": stage_name, "phase": phase}


def _train_stage(arm: str, seed: int, matrix: Mapping[str, Any]) -> Dict[str, Any]:
    spec = matrix["arms"][arm]
    stage_name = f"train_{arm}_s{seed}"
    reward_weights = json.dumps(spec["phase_rewards"], sort_keys=True, separators=(",", ":"))
    stage: Dict[str, Any] = {
        "name": stage_name,
        "type": "train_three_body",
        "model_path": "initial",
        "fdm_checkpoint": f"${{roles_root}}/sft_fdm_s{seed}/final",
        "idm_checkpoint": f"${{roles_root}}/sft_idm_s{seed}/final",
        "output_dir": f"${{arms_root}}/{arm}/train_s{seed}",
        "args": {
            "arm": arm,
            "phases": ",".join(spec["phases"]),
            "phase_reward_weights": reward_weights,
            "retention_policy": str(matrix["retention_policy"]),
            "num_iterations": int(spec["num_iterations"]),
            "steps_per_phase": int(spec["steps_per_phase"]),
            "per_device_batch_size": 1,
            "num_generations": 4,
            "chunk_size": 1,
            "learning_rate": 1e-6,
            "beta": 0.04,
            "gen_len": int(matrix["primary_grid"]["gen_len"]),
            "gradient_checkpointing": True,
            "max_completion_length": 128,
            "our_temperature": float(matrix["sampling"]["temperature"]),
            "our_top_p": float(matrix["sampling"]["top_p"]),
            "our_top_k": int(matrix["sampling"]["top_k"]),
            "seed": int(seed),
            "resume_from_checkpoint": False,
        },
    }
    if "pam" in spec["phases"]:
        stage["pam_checkpoint"] = f"${{roles_root}}/sft_pam_s{seed}/final"
    return stage


def _eval_stage(
    name: str,
    task: str,
    mode: str,
    model_path: Any,
    output: str,
    *,
    data_split: str = "val",
    plan_mode: str | None = None,
    pam_model_path: Any = None,
) -> Dict[str, Any]:
    stage: Dict[str, Any] = {
        "name": name,
        "type": "eval",
        "task": task,
        "mode": mode,
        "model_path": model_path,
        "data_path": f"${{dataset_root}}/tokenized/trajectory_{task}/{data_split}/hf_dataset",
        "output": output,
    }
    if plan_mode is not None:
        stage["plan_mode"] = plan_mode
    if pam_model_path is not None:
        stage["pam_model_path"] = pam_model_path
    return stage


def _val_output(arm: str, label: str, seed: int) -> str:
    return f"${{arms_root}}/{arm}/evaluations/{label}_s{seed}.json"


def arm_config(arm: str, matrix: Mapping[str, Any]) -> Dict[str, Any]:
    seeds = [int(seed) for seed in matrix["seeds"]]
    stages: List[Dict[str, Any]] = []
    for seed in seeds:
        train_name = f"train_{arm}_s{seed}"
        stages.append(_train_stage(arm, seed, matrix))
        fdm = _three_body_ref(train_name, "fdm")
        idm = _three_body_ref(train_name, "idm")
        pam = _three_body_ref(train_name, "pam")
        if arm == "full":
            stages.extend(
                [
                    _eval_stage(
                        f"eval_pam_full_s{seed}",
                        "pam",
                        "plan_ranking",
                        pam,
                        _val_output("full", "pam_full", seed),
                    ),
                    _eval_stage(
                        f"eval_h2_full_s{seed}",
                        "idm",
                        "action_eval",
                        idm,
                        _val_output("full", "full", seed),
                    ),
                    _eval_stage(
                        f"eval_full_fdm_pam_s{seed}",
                        "fdm",
                        "fdm_rollout",
                        fdm,
                        _val_output("full", "full_fdm_pam", seed),
                        plan_mode="pam",
                        pam_model_path=pam,
                    ),
                    _eval_stage(
                        f"eval_full_fdm_copy_s{seed}",
                        "fdm",
                        "fdm_rollout",
                        fdm,
                        _val_output("full", "full_fdm_copy", seed),
                        plan_mode="copy",
                        pam_model_path=pam,
                    ),
                ]
            )
            for mode in (
                "noop",
                "no_plan",
                "shuffled",
                "length_matched",
                "perturb_1",
                "perturb_2",
            ):
                stages.append(
                    _eval_stage(
                        f"eval_full_fdm_{mode}_s{seed}",
                        "fdm",
                        "fdm_rollout",
                        fdm,
                        _val_output("full", f"full_fdm_{mode}", seed),
                        plan_mode=mode,
                        pam_model_path=pam,
                    )
                )
        elif arm == "no_pam_reward":
            stages.extend(
                [
                    _eval_stage(
                        f"eval_h2_no_pam_reward_s{seed}",
                        "idm",
                        "action_eval",
                        idm,
                        _val_output("no_pam_reward", "no_pam_reward", seed),
                    ),
                    _eval_stage(
                        f"eval_no_pam_reward_fdm_pam_s{seed}",
                        "fdm",
                        "fdm_rollout",
                        fdm,
                        _val_output("no_pam_reward", "no_pam_reward_fdm_pam", seed),
                        plan_mode="pam",
                        pam_model_path=pam,
                    ),
                ]
            )
        elif arm == "two_body":
            stages.append(
                _eval_stage(
                    f"eval_two_body_fdm_copy_s{seed}",
                    "fdm",
                    "fdm_rollout",
                    fdm,
                    _val_output("two_body", "two_body_fdm_copy", seed),
                    plan_mode="copy",
                )
            )
        else:
            raise ValueError(f"unknown arm in matrix: {arm}")
    return {
        "name": f"paper_pam_{arm}",
        "matrix_version": int(matrix["version"]),
        "arm": arm,
        "defaults": _arm_defaults(matrix, arm),
        "assets": _assets(),
        "rounds": [stages],
    }


def _comparison_args(matrix: Mapping[str, Any], *, h4: bool = False) -> Dict[str, Any]:
    comparison = dict(matrix["comparison"])
    args: Dict[str, Any] = {
        "allow_failure": True,
        "bootstrap_samples": int(matrix["bootstrap_samples"]),
        "seed": int(matrix["bootstrap_seed"]),
        "alpha": 0.05,
        "expected_split": "val",
        "require_training_seeds": ",".join(str(seed) for seed in matrix["seeds"]),
        "h1_arm": comparison["h1_arm"],
        "h2_candidate": comparison["h2_candidate"],
        "h2_control": comparison["h2_control"],
        "h3_candidate": comparison["h3_candidate"],
        "h3_control_copy": comparison["h3_control_copy"],
        "h3_control_no_pam": comparison["h3_control_no_pam"],
        "h3_support": comparison["h3_support"],
    }
    if h4:
        args["h4_candidate"] = comparison["h4_candidate"]
        args["h4_control"] = comparison["h4_control"]
        args["h4_locked_test"] = True
        args["freeze_id"] = "${SWIRL_FREEZE_ID:-}"
    return args


def _val_arms(matrix: Mapping[str, Any]) -> List[Dict[str, Any]]:
    seeds = [int(seed) for seed in matrix["seeds"]]
    arms: List[Dict[str, Any]] = []
    for seed in seeds:
        arms.extend(
            [
                {"name": "pam_full", "seed": seed, "path": _val_output("full", "pam_full", seed)},
                {"name": "full", "seed": seed, "path": _val_output("full", "full", seed)},
                {"name": "no_pam_reward", "seed": seed, "path": _val_output("no_pam_reward", "no_pam_reward", seed)},
                {"name": "full_fdm_pam", "seed": seed, "path": _val_output("full", "full_fdm_pam", seed)},
                {"name": "full_fdm_copy", "seed": seed, "path": _val_output("full", "full_fdm_copy", seed)},
                {"name": "no_pam_reward_fdm_pam", "seed": seed, "path": _val_output("no_pam_reward", "no_pam_reward_fdm_pam", seed)},
                {"name": "two_body_fdm_copy", "seed": seed, "path": _val_output("two_body", "two_body_fdm_copy", seed)},
            ]
        )
    return arms


def gate_config(matrix: Mapping[str, Any]) -> Dict[str, Any]:
    defaults = _arm_defaults(matrix, "gate")
    defaults["output_root"] = (
        "${SWIRL_ARMS_ROOT:-outputs/paper_pam/runs/c3n2}/gates/validation"
    )
    return {
        "name": "paper_pam_gate_val",
        "matrix_version": int(matrix["version"]),
        "defaults": defaults,
        "assets": _assets(),
        "rounds": [
            [
                {
                    "name": "gate_val",
                    "type": "compare_arms",
                    "arms": _val_arms(matrix),
                    "output_dir": "${arms_root}/gates/validation",
                    "args": _comparison_args(matrix),
                }
            ]
        ],
    }


def test_config(matrix: Mapping[str, Any]) -> Dict[str, Any]:
    seeds = [int(seed) for seed in matrix["seeds"]]
    defaults = _arm_defaults(matrix, "test")
    defaults.update(
        {
            "output_root": "${SWIRL_ARMS_ROOT:-outputs/paper_pam/runs/c3n2}/gates/locked_test",
            "test_root": "${SWIRL_TEST_ROOT:-outputs/paper_pam/locked_test}",
        }
    )
    stages: List[Dict[str, Any]] = []
    arms = _val_arms(matrix)
    for seed in seeds:
        full_fdm = f"${{arms_root}}/full/train_s{seed}/fdm_iter2/final"
        full_pam = f"${{arms_root}}/full/train_s{seed}/pam_iter2/final"
        for split in ("id_test", "ood_test"):
            for name, plan_mode, pam_path in (
                ("full_fdm_pam_test", "pam", full_pam),
                ("full_fdm_copy_test", "copy", None),
            ):
                stage_name = f"eval_{name}_{split}_s{seed}"
                output = f"${{test_root}}/evaluations/{name}_{split}_s{seed}.json"
                stages.append(
                    _eval_stage(
                        stage_name,
                        "fdm",
                        "fdm_rollout",
                        full_fdm,
                        output,
                        data_split=split,
                        plan_mode=plan_mode,
                        pam_model_path=pam_path,
                    )
                )
                arms.append({"name": name, "seed": seed, "path": output})
    stages.append(
        {
            "name": "gate_locked_test",
            "type": "compare_arms",
            "arms": arms,
            "output_dir": "${arms_root}/gates/locked_test",
            "args": _comparison_args(matrix, h4=True),
        }
    )
    return {
        "name": "paper_pam_test",
        "matrix_version": int(matrix["version"]),
        "defaults": defaults,
        "assets": _assets(),
        "rounds": [stages],
    }


def materialize(matrix: Mapping[str, Any], output_dir: Path) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    configs: Dict[str, Dict[str, Any]] = {
        "paper_pam.json": primary_config(matrix),
        "paper_pam_gate_val.json": gate_config(matrix),
        "paper_pam_test.json": test_config(matrix),
    }
    for arm in matrix["arms"]:
        configs[f"paper_pam_{arm}.json"] = arm_config(arm, matrix)
    for grid in matrix["sensitivity_grids"]:
        configs[f"paper_pam_grid_{grid['name']}.json"] = grid_config(grid, matrix)
    written = []
    for name, payload in configs.items():
        path = output_dir / name
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    for path in materialize(matrix, args.output_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
