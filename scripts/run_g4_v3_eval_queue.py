#!/usr/bin/env python3
"""Wait for G4 training, run validation-only evaluations, and write the validation gate."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path("/data/swirl-with-pam")
REPO = WORKSPACE / "repo"
OUT_ROOT = REPO / "outputs" / "paper_pam" / "g4_v3"
LOG_ROOT = WORKSPACE / "logs"
TMP_ROOT = WORKSPACE / "tmp"
WORK_ROOT = TMP_ROOT / "g4_v3_eval"
PY = WORKSPACE / "envs" / "swirl" / "bin" / "python"
TRAIN_STATUS = OUT_ROOT / "queue_status.json"
EVAL_STATUS = OUT_ROOT / "eval_queue_status.json"
EVAL_LOCK = WORK_ROOT / "eval_queue.lock"
EVAL_LOG = LOG_ROOT / "g4_v3_eval_queue.log"
GATE_LOG = LOG_ROOT / "g4_v3_gate_val.log"
PROTOCOL_CANDIDATES = (
    REPO / "docs" / "PAPER" / "G4_THREE_BODY_V3_PROTOCOL.json",
    TMP_ROOT / "G4_THREE_BODY_V3_PROTOCOL.json",
)
PROTOCOL_PATH = next((path for path in PROTOCOL_CANDIDATES if path.is_file()), PROTOCOL_CANDIDATES[0])
PROTOCOL_SHA256 = "a6ca444fd404c79da38fa95f6b931cf0185745b0e7f5b24fcd5cd1c4dfa1d858"
GATE_CONFIG = "configs/experiments/paper_pam_g4_v3_gate_val.json"
ARM_CONFIGS = {
    "two_body": "configs/experiments/paper_pam_g4_v3_two_body.json",
    "no_pam_reward": "configs/experiments/paper_pam_g4_v3_no_pam_reward.json",
    "full": "configs/experiments/paper_pam_g4_v3_full.json",
}
SEEDS = (42, 43, 44)
EXPECTED_JOB_COUNTS = {"two_body": 1, "no_pam_reward": 2, "full": 10}
REQUIRED_PHASES = {
    "two_body": ("fdm", "idm"),
    "no_pam_reward": ("fdm", "idm", "pam"),
    "full": ("fdm", "idm", "pam"),
}
GENERATION_SEEDS = [42, 43, 44, 45]
GPU_COUNT = 8
EXPECTED_TOTAL_SAMPLES = 3168
EXPECTED_EVAL_COUNT = 39
EXPECTED_GATE_COUNT = 21

ENV_DEFAULTS = {
    "SWIRL_WORKSPACE": str(WORKSPACE),
    "SWIRL_REPO": str(REPO),
    "SWIRL_PYTHON": str(PY),
    "SWIRL_RAW_DATASET_ROOT": "/data/swirl-with-pam/assets/datasets/raw",
    "SWIRL_DATASET_ROOT": "outputs/paper_pam/data/c3n2",
    "SWIRL_MODEL_DIR": "/data/swirl-with-pam/assets/models/Liquid_V1_7B",
    "SWIRL_IDP_REWARD_MODEL_DIR": "/data/swirl-with-pam/assets/models/swirl_official_idm_iter1",
    "SWIRL_FDM_REWARD_MODEL_DIR": "/data/swirl-with-pam/assets/models/domino_swirl_fdm",
    "SWIRL_ROLES_ROOT": "outputs/paper_pam/roles/c3n2",
    "SWIRL_G4_ARMS_ROOT": "outputs/paper_pam/g4_v3",
    "SWIRL_VQ_CONFIG": "/data/swirl-with-pam/assets/vision_tokenizers/chameleon/vqgan.yaml",
    "SWIRL_VQ_CHECKPOINT": "/data/swirl-with-pam/assets/vision_tokenizers/chameleon/vqgan.ckpt",
    "SWIRL_LPIPS_CHECKPOINT": "/data/swirl-with-pam/outputs/paper_pam/cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
    "TORCH_HOME": "/data/swirl-with-pam/outputs/paper_pam/cache/torch",
    "HF_HOME": "/data/swirl-with-pam/cache/huggingface",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "SWIRL_TRACK_MODE": "disabled",
    "SWANLAB_MODE": "disabled",
    "TMPDIR": str(TMP_ROOT),
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "8",
    "MASTER_ADDR": "127.0.0.1",
    "RANK": "0",
    "LOCAL_RANK": "0",
    "WORLD_SIZE": "1",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def configure_env() -> None:
    for key, value in ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)
    bin_dir = str(PY.parent)
    path_parts = os.environ.get("PATH", "").split(":")
    if bin_dir not in path_parts:
        os.environ["PATH"] = bin_dir + ":" + os.environ.get("PATH", "")


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flag_value(command: list[str], flag: str) -> str | None:
    for index in range(len(command) - 1, 0, -1):
        if command[index - 1] == flag:
            return command[index]
    return None


def flag_present(command: list[str], flag: str) -> bool:
    return flag in command


def set_flag(command: list[str], flag: str, value: str) -> list[str]:
    for index in range(len(command) - 2, -1, -1):
        if command[index] == flag:
            command[index + 1] = value
            return command
    command.extend([flag, value])
    return command


def strip_tracking_args(command: list[str]) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token == "--enable_tracking":
            index += 1
            continue
        if token in {"--tracking_project", "--run_name"} and index + 1 < len(command):
            index += 2
            continue
        result.append(token)
        index += 1
    return result


def child_env(gpu: int | None = None) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONUNBUFFERED": "1",
            "SWIRL_TRACK_MODE": "disabled",
            "SWANLAB_MODE": "disabled",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "8",
        }
    )
    if gpu is not None:
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "RANK": "0",
                "LOCAL_RANK": "0",
                "WORLD_SIZE": "1",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(29780 + gpu),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
    return environment


def validate_protocol() -> dict:
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError(f"frozen protocol file missing: {PROTOCOL_PATH}")
    protocol_sha = sha256_file(PROTOCOL_PATH)
    if protocol_sha != PROTOCOL_SHA256:
        raise RuntimeError(
            f"frozen protocol hash mismatch: {protocol_sha} != {PROTOCOL_SHA256} "
            f"({PROTOCOL_PATH})"
        )
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("protocol_version") != "g4_three_body_v3":
        raise RuntimeError(f"unexpected protocol_version: {protocol.get('protocol_version')!r}")
    if int(protocol.get("protocol_revision", 0)) != 2:
        raise RuntimeError(f"unexpected protocol_revision: {protocol.get('protocol_revision')!r}")
    scope = protocol.get("scope") or {}
    if scope.get("validation_only_until_final_freeze") is not True:
        raise RuntimeError("protocol does not require validation-only until final freeze")
    if not {"id_test", "ood_test"}.issubset(set(scope.get("test_splits_locked") or [])):
        raise RuntimeError("protocol test split lock is missing")
    evaluation = protocol.get("evaluation") or {}
    if [int(value) for value in evaluation.get("generation_seeds", [])] != GENERATION_SEEDS:
        raise RuntimeError("protocol generation seed set changed")
    if int(evaluation.get("max_new_tokens", 0)) != 256:
        raise RuntimeError("protocol max_new_tokens changed")
    if evaluation.get("per_seed_eval_counts") != EXPECTED_JOB_COUNTS:
        raise RuntimeError("protocol per-seed eval counts changed")
    hashes = protocol.get("code_and_config_hashes") or {}
    if not hashes:
        raise RuntimeError("protocol has no code/config hashes")
    for relative, expected in hashes.items():
        path = REPO / relative
        if not path.is_file():
            raise RuntimeError(f"frozen protocol file missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"hash mismatch for frozen protocol file {relative}: {actual} != {expected}")
    return protocol


def build_jobs(protocol: dict) -> tuple[list[dict], dict, dict]:
    for path in (str(REPO), str(REPO / "src"), str(REPO / "scripts")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import run_experiment as rx

    jobs: list[dict] = []
    outputs_by_path: dict[str, dict] = {}
    data_paths_by_task: dict[str, str] = {}
    counts: dict[tuple[str, int], int] = defaultdict(int)
    for arm, config_relative in ARM_CONFIGS.items():
        config_path = REPO / config_relative
        config = rx.load_config(config_path)
        defaults = dict(config["defaults"])
        output_root = Path(rx._abs_path(REPO, defaults["output_root"]))
        stage_specs = {
            f"r{round_index}_{name}": spec
            for round_index, name, spec in rx.iter_stages(config)
        }
        for round_index, name, spec in rx.iter_stages(config):
            if spec.get("type") != "eval":
                continue
            stage_key = f"r{round_index}_{name}"
            context = rx.PipelineContext(
                repo_root=REPO,
                config=config,
                defaults=defaults,
                output_root=output_root,
                round_index=round_index,
                stage_specs=stage_specs,
            )
            prepared = rx.prepare_stage(
                context,
                stage_key,
                spec,
                WORK_ROOT / "prepared" / stage_key,
            )
            command = [str(part) for part in prepared["command"]]
            task = flag_value(command, "--task")
            mode = flag_value(command, "--mode")
            model_path = flag_value(command, "--model_path")
            pam_model_path = flag_value(command, "--pam_model_path")
            data_path = flag_value(command, "--data_path")
            output_value = flag_value(command, "--output")
            if not all([task, mode, model_path, data_path, output_value]):
                raise RuntimeError(f"incomplete eval command for {name}")
            if task not in {"fdm", "idm", "pam"}:
                raise RuntimeError(f"unexpected eval task for {name}: {task!r}")
            if mode not in {"plan_ranking", "action_eval", "fdm_rollout"}:
                raise RuntimeError(f"unexpected eval mode for {name}: {mode!r}")
            if "id_test" in json.dumps(spec) or "ood_test" in json.dumps(spec):
                raise RuntimeError(f"test split referenced in eval stage {name}")
            data_root = Path(data_path)
            if (
                data_root.name != "hf_dataset"
                or data_root.parent.name != "val"
                or data_root.parent.parent.name != f"trajectory_{task}"
            ):
                raise RuntimeError(f"eval stage {name} is not validation-only: {data_path}")
            if task in data_paths_by_task and data_paths_by_task[task] != data_path:
                raise RuntimeError(f"inconsistent validation data path for task {task}")
            data_paths_by_task[task] = data_path
            if Path(model_path).name != "final" or Path(model_path).parent.name != f"{task}_iter2":
                raise RuntimeError(f"eval stage {name} is not using a final {task}_iter2 checkpoint: {model_path}")
            if pam_model_path is not None:
                pam_checkpoint = Path(pam_model_path)
                if pam_checkpoint.name != "final" or pam_checkpoint.parent.name != "pam_iter2":
                    raise RuntimeError(f"eval stage {name} is not using a final pam_iter2 checkpoint: {pam_model_path}")
            if mode == "fdm_rollout" and flag_value(command, "--plan_mode") == "pam" and not pam_model_path:
                raise RuntimeError(f"FDM PAM rollout {name} has no pam_model_path")
            if flag_value(command, "--generation_seeds") != "42,43,44,45":
                raise RuntimeError(f"unexpected generation seeds for {name}")
            if flag_value(command, "--max_new_tokens") != "256":
                raise RuntimeError(f"unexpected max_new_tokens for {name}")
            if flag_value(command, "--gen_len") != "2":
                raise RuntimeError(f"unexpected gen_len for {name}")
            if flag_value(command, "--temperature") != "0.75":
                raise RuntimeError(f"unexpected temperature for {name}")
            if flag_value(command, "--top_p") != "0.96":
                raise RuntimeError(f"unexpected top_p for {name}")
            if flag_value(command, "--top_k") != "4096":
                raise RuntimeError(f"unexpected top_k for {name}")
            if flag_value(command, "--seed") != "42":
                raise RuntimeError(f"unexpected eval seed for {name}")
            if task == "fdm":
                for required_flag in (
                    "--vq_vae_config_path",
                    "--vq_vae_checkpoint_path",
                    "--lpips_checkpoint",
                    "--require_lpips",
                ):
                    if not flag_present(command, required_flag):
                        raise RuntimeError(f"FDM eval {name} missing {required_flag}")
                if not flag_value(command, "--vq_vae_config_path") or not flag_value(
                    command, "--vq_vae_checkpoint_path"
                ) or not flag_value(command, "--lpips_checkpoint"):
                    raise RuntimeError(f"FDM eval {name} missing decoder/LPIPS paths")
            plan_mode = spec.get("plan_mode")
            command_plan_mode = flag_value(command, "--plan_mode")
            if command_plan_mode is not None and command_plan_mode != plan_mode:
                raise RuntimeError(f"plan_mode mismatch for {name}")
            if mode != "fdm_rollout" and plan_mode is not None:
                raise RuntimeError(f"non-FDM eval {name} has plan_mode")
            if mode == "fdm_rollout" and not plan_mode:
                raise RuntimeError(f"FDM eval {name} has no plan_mode")
            model_spec = spec.get("model_path")
            if isinstance(model_spec, dict):
                match = re.search(r"_s(\d+)$", str(model_spec.get("name", "")))
            else:
                match = re.search(r"_s(\d+)$", str(model_spec or ""))
            if not match:
                raise RuntimeError(f"could not resolve seed for {name}")
            seed = int(match.group(1))
            if seed not in SEEDS:
                raise RuntimeError(f"unexpected seed {seed} for {name}")
            output_path = str(Path(output_value))
            if output_path in outputs_by_path:
                raise RuntimeError(f"duplicate eval output path: {output_path}")
            job = {
                "stage": name,
                "stage_key": stage_key,
                "arm": arm,
                "seed": seed,
                "task": task,
                "mode": mode,
                "plan_mode": plan_mode,
                "model_path": model_path,
                "pam_model_path": pam_model_path,
                "data_path": data_path,
                "output": output_path,
                "protocol_path": str(Path(output_path).with_name(Path(output_path).stem + ".protocol.json")),
                "command": command,
                "config": config_relative,
                "multiplicity": 1 if mode == "plan_ranking" else len(GENERATION_SEEDS),
                "plan_bank_needed": mode == "plan_ranking" or plan_mode in {"shuffled", "length_matched"},
                "gate_required": False,
            }
            jobs.append(job)
            outputs_by_path[output_path] = job
            counts[(arm, seed)] += 1

    for arm in ARM_CONFIGS:
        for seed in SEEDS:
            actual = counts.get((arm, seed), 0)
            expected = EXPECTED_JOB_COUNTS[arm]
            if actual != expected:
                raise RuntimeError(f"expected {expected} eval stages for {arm}@{seed}, found {actual}")
    if len(jobs) != EXPECTED_EVAL_COUNT:
        raise RuntimeError(f"expected {EXPECTED_EVAL_COUNT} eval stages, found {len(jobs)}")
    if set(data_paths_by_task) != {"fdm", "idm", "pam"}:
        raise RuntimeError(f"missing validation task data paths: {sorted(data_paths_by_task)}")

    gate_config = rx.load_config(REPO / GATE_CONFIG)
    gate_defaults = dict(gate_config["defaults"])
    gate_output_root = Path(rx._abs_path(REPO, gate_defaults["output_root"]))
    gate_stage_specs = {
        f"r{round_index}_{name}": spec
        for round_index, name, spec in rx.iter_stages(gate_config)
    }
    gate_round, gate_name, gate_spec = next(
        (ri, name, spec)
        for ri, name, spec in rx.iter_stages(gate_config)
        if spec.get("type") == "compare_arms"
    )
    if gate_name != "gate_val":
        raise RuntimeError(f"unexpected gate stage name: {gate_name!r}")
    if "id_test" in json.dumps(gate_spec) or "ood_test" in json.dumps(gate_spec):
        raise RuntimeError("gate config references locked test splits")
    gate_args = dict(gate_spec.get("args") or {})
    if gate_args.get("expected_split") != "val":
        raise RuntimeError("gate config expected_split is not val")
    if gate_args.get("require_training_seeds") != "42,43,44":
        raise RuntimeError("gate config training seed set changed")
    if int(gate_args.get("bootstrap_samples", 0)) != 2000:
        raise RuntimeError("gate bootstrap samples changed")
    if int(gate_args.get("seed", 0)) != 42:
        raise RuntimeError("gate bootstrap seed changed")
    if abs(float(gate_args.get("alpha", 0.0)) - 0.05) > 1e-12:
        raise RuntimeError("gate alpha changed")
    if gate_args.get("allow_failure") is not True:
        raise RuntimeError("gate allow_failure is not true")
    gate_output_dir = Path(rx._abs_path(REPO, gate_spec["output_dir"]))
    if gate_output_dir != gate_output_root:
        raise RuntimeError(f"gate output dir mismatch: {gate_output_dir} != {gate_output_root}")
    gate_required_paths: set[str] = set()
    for arm in gate_spec.get("arms") or []:
        path = str(Path(rx._abs_path(REPO, arm["path"])))
        if path not in outputs_by_path:
            raise RuntimeError(f"gate arm path has no scheduled eval stage: {path}")
        gate_required_paths.add(path)
        outputs_by_path[path]["gate_required"] = True
    if len(gate_required_paths) != EXPECTED_GATE_COUNT:
        raise RuntimeError(f"expected {EXPECTED_GATE_COUNT} gate inputs, found {len(gate_required_paths)}")
    gate_context = rx.PipelineContext(
        repo_root=REPO,
        config=gate_config,
        defaults=gate_defaults,
        output_root=gate_output_root,
        round_index=gate_round,
        stage_specs=gate_stage_specs,
    )
    gate_prepared = rx.prepare_stage(
        gate_context,
        f"r{gate_round}_{gate_name}",
        gate_spec,
        WORK_ROOT / "prepared" / "gate_val",
    )
    gate_command = [str(part) for part in gate_prepared.get("command") or []]
    if not gate_command:
        raise RuntimeError("could not prepare gate stage command")
    if flag_value(gate_command, "--output_dir") != str(gate_output_dir):
        raise RuntimeError("prepared gate command output_dir mismatch")
    gate_info = {
        "config": GATE_CONFIG,
        "stage": gate_name,
        "output_dir": str(gate_output_dir),
        "required_paths": sorted(gate_required_paths),
        "command": gate_command,
    }
    jobs.sort(
        key=lambda job: (
            0 if job["mode"] == "plan_ranking" else 1 if job["mode"] == "action_eval" else 2,
            0 if job["gate_required"] else 1,
            job["seed"],
            job["stage"],
        )
    )
    return jobs, gate_info, gate_config


def validate_assets(gate_config: dict, jobs: list[dict]) -> None:
    defaults = gate_config.get("defaults") or {}
    assets = gate_config.get("assets") or {}
    for key in ("vq_vae_config_path", "vq_vae_checkpoint_path", "lpips_checkpoint"):
        value = assets.get(key)
        if not value or not Path(value).is_file():
            raise RuntimeError(f"missing eval asset {key}: {value}")
    expected_lpips = assets.get("lpips_checkpoint_sha256")
    if expected_lpips and sha256_file(Path(assets["lpips_checkpoint"])) != expected_lpips:
        raise RuntimeError("LPIPS checkpoint hash does not match frozen config")
    if assets.get("require_lpips") is not True or assets.get("require_vq_import") is not True:
        raise RuntimeError("frozen eval asset requirements are not enabled")
    for task in ("fdm", "idm", "pam"):
        data_dir = REPO / str(defaults["dataset_root"]) / "tokenized" / f"trajectory_{task}" / "val" / "hf_dataset"
        if not data_dir.is_dir():
            raise RuntimeError(f"missing validation dataset: {data_dir}")
    for job in jobs:
        if not Path(job["data_path"]).is_dir():
            raise RuntimeError(f"missing validation data for {job['stage']}: {job['data_path']}")


def training_supervisor_pids() -> list[int]:
    result = subprocess.run(
        ["ps", "-eo", "pid=,args="],
        capture_output=True,
        text=True,
        check=False,
    )
    pids: list[int] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_text, args = parts
        if "run_g4_queue.py" not in args:
            continue
        if "run_g4_v3_eval_queue.py" in args:
            continue
        try:
            pids.append(int(pid_text))
        except ValueError:
            continue
    return pids


def required_checkpoints() -> list[Path]:
    checkpoints: list[Path] = []
    for arm in ARM_CONFIGS:
        for seed in SEEDS:
            for phase in REQUIRED_PHASES[arm]:
                checkpoints.append(
                    OUT_ROOT / arm / f"train_s{seed}" / f"{phase}_iter2" / "final"
                )
    return checkpoints


def checkpoint_complete(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = read_json(index_path)
        except Exception:
            return False
        weight_map = index.get("weight_map") or {}
        if not weight_map:
            return False
        return all((path / filename).is_file() for filename in set(weight_map.values()))
    return (path / "pytorch_model.bin").is_file() or bool(list(path.glob("model*.safetensors")))


def missing_checkpoints() -> list[str]:
    return [str(path) for path in required_checkpoints() if not checkpoint_complete(path)]


def load_training_status() -> dict:
    if not TRAIN_STATUS.is_file():
        return {}
    try:
        return read_json(TRAIN_STATUS)
    except Exception:
        return {}


def write_eval_status(status_obj: dict) -> None:
    status_obj["updated_at"] = now()
    atomic_write_json(EVAL_STATUS, status_obj)


def wait_for_training(status_obj: dict) -> dict:
    expected_keys = [f"{arm}@{seed}" for arm in ARM_CONFIGS for seed in SEEDS]
    last_log = 0.0
    stale_checks = 0
    last_signature = None
    while True:
        training = load_training_status()
        training_jobs = training.get("jobs") or {}
        missing_jobs = [key for key in expected_keys if key not in training_jobs]
        failed_jobs = [
            key
            for key in expected_keys
            if training_jobs.get(key, {}).get("status") in {"failed", "cancelled"}
        ]
        all_success = not missing_jobs and all(
            training_jobs.get(key, {}).get("status") == "success"
            and training_jobs.get(key, {}).get("returncode") == 0
            for key in expected_keys
        )
        finalized = bool(training.get("finished_at")) or training.get("status") == "success"
        missing_ckpt = missing_checkpoints()
        supervisor_pids = training_supervisor_pids()
        active_jobs = [
            key
            for key in expected_keys
            if training_jobs.get(key, {}).get("status") == "running"
        ]
        completed_jobs = [
            key
            for key in expected_keys
            if training_jobs.get(key, {}).get("status") == "success"
            and training_jobs.get(key, {}).get("returncode") == 0
        ]
        status_obj["training_wait"] = {
            "checked_at": now(),
            "all_success": all_success,
            "finalized": finalized,
            "completed_jobs": len(completed_jobs),
            "expected_jobs": len(expected_keys),
            "active_jobs": active_jobs,
            "missing_jobs": missing_jobs,
            "failed_jobs": failed_jobs,
            "missing_checkpoints": missing_ckpt,
            "supervisor_pids": supervisor_pids,
        }
        signature = (
            all_success,
            finalized,
            len(completed_jobs),
            tuple(active_jobs),
            len(missing_ckpt),
            len(supervisor_pids),
        )
        if failed_jobs:
            write_eval_status(status_obj)
            raise RuntimeError(f"training jobs failed: {failed_jobs}")
        if all_success and not missing_ckpt and (finalized or not supervisor_pids):
            status_obj["training_wait"]["ready_at"] = now()
            write_eval_status(status_obj)
            log(
                f"training complete: {len(completed_jobs)}/{len(expected_keys)} jobs successful; "
                f"final checkpoints verified; training_status={training.get('updated_at')}"
            )
            return training
        if not supervisor_pids:
            stale_checks += 1
            if stale_checks >= 4:
                write_eval_status(status_obj)
                raise RuntimeError(
                    "training supervisor is not running and training is incomplete: "
                    f"missing_checkpoints={missing_ckpt[-5:]} missing_jobs={missing_jobs} "
                    f"active_jobs={active_jobs}"
                )
        else:
            stale_checks = 0
        if time.time() - last_log >= 60 or signature != last_signature:
            log(
                f"waiting for training: completed={len(completed_jobs)}/{len(expected_keys)} "
                f"active={active_jobs} missing_checkpoints={len(missing_ckpt)} "
                f"supervisor_pids={supervisor_pids}"
            )
            last_log = time.time()
        last_signature = signature
        write_eval_status(status_obj)
        time.sleep(20)


def ensure_shards(task: str, data_path: str) -> dict:
    base = WORK_ROOT / "datasets" / task
    meta_path = base / "meta.json"
    shard_dirs = [base / f"shard{index}" for index in range(GPU_COUNT)]
    if meta_path.is_file() and all(path.is_dir() for path in shard_dirs):
        meta = read_json(meta_path)
        if (
            meta.get("task") == task
            and meta.get("num_shards") == GPU_COUNT
            and len(meta.get("shard_lengths") or []) == GPU_COUNT
            and sum(int(length) for length in meta["shard_lengths"])
            == int(meta.get("num_samples", -1))
        ):
            return meta
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    from datasets import load_from_disk

    dataset = load_from_disk(data_path)
    lengths: list[int] = []
    for index in range(GPU_COUNT):
        shard = dataset.shard(num_shards=GPU_COUNT, index=index, contiguous=True)
        lengths.append(len(shard))
        shard.save_to_disk(str(base / f"shard{index}"))
    meta = {
        "task": task,
        "source": data_path,
        "num_samples": len(dataset),
        "num_shards": GPU_COUNT,
        "shard_lengths": lengths,
        "created_at": now(),
    }
    if sum(lengths) != len(dataset):
        raise RuntimeError(f"shard length mismatch for {task}: {lengths} vs {len(dataset)}")
    atomic_write_json(meta_path, meta)
    log(f"created {GPU_COUNT} validation shards for {task}: lengths={lengths} total={len(dataset)}")
    return meta


def expected_record_count(job: dict, meta: dict, shard_index: int | None = None) -> int:
    samples = int(meta["num_samples"]) if shard_index is None else int(meta["shard_lengths"][shard_index])
    return samples * int(job["multiplicity"])


def validate_eval_artifact(
    path: Path,
    job: dict,
    expected_records: int,
    expected_data_path: str,
) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing artifact {path}"
    try:
        payload = read_json(path)
    except Exception as exc:
        return False, f"unreadable JSON {path}: {exc}"
    records = payload.get("records")
    summary = payload.get("summary")
    if not isinstance(records, list) or not isinstance(summary, dict):
        return False, f"malformed payload in {path}"
    if len(records) != expected_records:
        return False, f"record count {len(records)} != {expected_records} in {path}"
    if summary.get("task") != job["task"]:
        return False, f"summary task mismatch in {path}"
    if summary.get("mode") != job["mode"]:
        return False, f"summary mode mismatch in {path}"
    expected_plan_mode = job["plan_mode"] if job["mode"] == "fdm_rollout" else None
    if summary.get("plan_mode") != expected_plan_mode:
        return False, f"summary plan_mode mismatch in {path}"
    if str(summary.get("model_path")) != str(job["model_path"]):
        return False, f"summary model_path mismatch in {path}"
    if str(summary.get("data_path")) != str(expected_data_path):
        return False, f"summary data_path mismatch in {path}"
    if int(summary.get("num_samples", -1)) != expected_records:
        return False, f"summary num_samples mismatch in {path}"
    protocol_file = path.with_name(path.stem + ".protocol.json")
    if not protocol_file.is_file():
        return False, f"missing protocol artifact {protocol_file}"
    if job["task"] == "fdm":
        if summary.get("require_lpips") is not True or summary.get("lpips_available") is not True:
            return False, f"LPIPS unavailable in FDM artifact {path}"
    for record in records:
        if str(record.get("split")) != "val":
            return False, f"non-validation split record in {path}"
    if job["mode"] in {"action_eval", "fdm_rollout"}:
        seeds = {
            int(record["generation_seed"])
            for record in records
            if record.get("generation_seed") is not None
        }
        if seeds != set(GENERATION_SEEDS):
            return False, f"generation seed mismatch in {path}: {sorted(seeds)}"
    return True, "ok"


def update_job(status_obj: dict, job: dict, **fields) -> None:
    status_obj["jobs"][job["stage"]].update(fields)
    status_obj["updated_at"] = now()


def terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def read_progress(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, handle.seek(0, 2) - 8192))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    matches = re.findall(r"\[eval\]\s+(\d+)/(\d+)", text)
    if not matches:
        return None
    return f"{matches[-1][0]}/{matches[-1][1]}"


def shard_command(job: dict, shard_index: int) -> list[str]:
    command = strip_tracking_args(list(job["command"]))
    set_flag(command, "--data_path", str(WORK_ROOT / "datasets" / job["task"] / f"shard{shard_index}"))
    set_flag(command, "--output", str(WORK_ROOT / "stages" / job["stage"] / f"shard{shard_index}.json"))
    if job["plan_bank_needed"]:
        set_flag(command, "--plan_bank_path", job["data_path"])
    command_text = " ".join(command)
    if "id_test" in command_text or "ood_test" in command_text or "--allow-test" in command:
        raise RuntimeError(f"validation-only guard rejected command for {job['stage']}")
    return command


def tail_text(path: Path, limit: int = 3000) -> str:
    try:
        data = path.read_bytes()[-limit:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def run_job(job: dict, meta: dict, status_obj: dict) -> None:
    stage_name = job["stage"]
    output_path = Path(job["output"])
    protocol_path = Path(job["protocol_path"])
    expected_total = expected_record_count(job, meta)
    valid, reason = validate_eval_artifact(output_path, job, expected_total, job["data_path"])
    if valid:
        update_job(
            status_obj,
            job,
            status="success",
            skipped=True,
            started_at=status_obj["jobs"][stage_name].get("started_at"),
            finished_at=now(),
            records=expected_total,
            detail="existing validated artifact",
        )
        write_eval_status(status_obj)
        log(f"SKIP {stage_name} (validated existing artifact, records={expected_total})")
        return
    if output_path.exists() and not valid:
        log(f"existing artifact for {stage_name} is incomplete ({reason}); recomputing")
    started_at = now()
    stage_start = time.monotonic()
    update_job(status_obj, job, status="running", started_at=started_at, finished_at=None, error=None)
    write_eval_status(status_obj)
    log(
        f"START {stage_name} task={job['task']} mode={job['mode']} "
        f"plan_mode={job['plan_mode']} arm={job['arm']} seed={job['seed']} "
        f"gate_required={job['gate_required']}"
    )

    stage_dir = WORK_ROOT / "stages" / stage_name
    log_dir = stage_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    shard_outputs = [stage_dir / f"shard{index}.json" for index in range(GPU_COUNT)]
    command_template = shard_command(job, 0)

    for attempt in range(1, 4):
        pending: list[int] = []
        for index in range(GPU_COUNT):
            expected_shard = expected_record_count(job, meta, index)
            shard_valid, _ = validate_eval_artifact(
                shard_outputs[index],
                job,
                expected_shard,
                str(WORK_ROOT / "datasets" / job["task"] / f"shard{index}"),
            )
            if not shard_valid:
                for stale in (
                    shard_outputs[index],
                    shard_outputs[index].with_name(shard_outputs[index].stem + ".protocol.json"),
                ):
                    try:
                        stale.unlink()
                    except FileNotFoundError:
                        pass
                pending.append(index)
        if not pending:
            break
        processes: dict[int, tuple[subprocess.Popen, object]] = {}
        failed: dict[int, int] = {}
        last_status_time = time.time()
        try:
            for index in pending:
                command = list(command_template)
                set_flag(command, "--data_path", str(WORK_ROOT / "datasets" / job["task"] / f"shard{index}"))
                set_flag(command, "--output", str(shard_outputs[index]))
                if job["plan_bank_needed"]:
                    set_flag(command, "--plan_bank_path", job["data_path"])
                log_path = log_dir / f"shard{index}.log"
                handle = log_path.open("ab")
                handle.write(
                    f"\n[{now()}] launch {stage_name} shard={index} attempt={attempt} "
                    f"cmd={shlex.join(command)}\n".encode("utf-8")
                )
                handle.flush()
                proc = subprocess.Popen(
                    command,
                    cwd=str(REPO),
                    env=child_env(index),
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes[index] = (proc, handle)
            while processes:
                for index in list(processes):
                    proc, handle = processes[index]
                    returncode = proc.poll()
                    if returncode is None:
                        continue
                    handle.write(f"\n[{now()}] exit shard={index} rc={returncode}\n".encode("utf-8"))
                    handle.flush()
                    handle.close()
                    del processes[index]
                    if returncode != 0:
                        failed[index] = returncode
                if failed:
                    for index in list(processes):
                        proc, handle = processes[index]
                        terminate_process(proc)
                        handle.write(f"\n[{now()}] terminated after sibling failure\n".encode("utf-8"))
                        handle.close()
                        del processes[index]
                    break
                if time.time() - last_status_time >= 60:
                    progress = {
                        str(index): read_progress(log_dir / f"shard{index}.log")
                        for index in range(GPU_COUNT)
                    }
                    progress = {key: value for key, value in progress.items() if value}
                    update_job(status_obj, job, progress=progress)
                    write_eval_status(status_obj)
                    log(f"PROGRESS {stage_name} shards={progress}")
                    last_status_time = time.time()
                time.sleep(10)
        finally:
            for index, (proc, handle) in list(processes.items()):
                terminate_process(proc)
                try:
                    handle.close()
                except Exception:
                    pass
                del processes[index]
        if not failed:
            still_valid = True
            for index in range(GPU_COUNT):
                expected_shard = expected_record_count(job, meta, index)
                shard_valid, shard_reason = validate_eval_artifact(
                    shard_outputs[index],
                    job,
                    expected_shard,
                    str(WORK_ROOT / "datasets" / job["task"] / f"shard{index}"),
                )
                if not shard_valid:
                    still_valid = False
                    log(f"INVALID SHARD {stage_name} shard={index}: {shard_reason}")
            if still_valid:
                break
        else:
            details = {
                index: tail_text(log_dir / f"shard{index}.log") for index in failed
            }
            for index, excerpt in details.items():
                log(f"FAILED SHARD {stage_name} shard={index} rc={failed[index]}\n{excerpt}")
        if attempt == 3:
            update_job(status_obj, job, status="failed", error=f"shards failed after retries: {failed}")
            write_eval_status(status_obj)
            raise RuntimeError(f"stage {stage_name} failed shard execution after retries: {failed}")
        log(f"RETRY {stage_name} attempt={attempt} failed_shards={sorted(failed) if failed else 'validation'}")
        time.sleep(15)

    merge_cmd = [
        str(PY),
        "scripts/merge_eval_shards.py",
        *[str(path) for path in shard_outputs],
        "--data_path",
        job["data_path"],
        "--output",
        job["output"],
        "--protocol_output",
        job["protocol_path"],
    ]
    merge_log = stage_dir / "merge.log"
    merged = False
    merge_error = ""
    for merge_attempt in range(1, 4):
        for stale in (output_path, protocol_path):
            if stale.exists():
                try:
                    stale.unlink()
                except FileNotFoundError:
                    pass
        with merge_log.open("ab") as handle:
            handle.write(f"\n[{now()}] merge attempt={merge_attempt} cmd={shlex.join(merge_cmd)}\n".encode("utf-8"))
            handle.flush()
            merge_result = subprocess.run(
                merge_cmd,
                cwd=str(REPO),
                env=child_env(None),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if merge_result.returncode != 0:
            merge_error = f"merge rc={merge_result.returncode}: {tail_text(merge_log)}"
        else:
            merged, merge_error = validate_eval_artifact(
                output_path,
                job,
                expected_total,
                job["data_path"],
            )
            if merged:
                break
        if merge_attempt < 3:
            time.sleep(15)
    if not merged:
        update_job(status_obj, job, status="failed", error=merge_error)
        write_eval_status(status_obj)
        raise RuntimeError(f"stage {stage_name} merge failed: {merge_error}")

    duration = time.monotonic() - stage_start
    update_job(
        status_obj,
        job,
        status="success",
        skipped=False,
        finished_at=now(),
        duration_sec=duration,
        records=expected_total,
        progress={},
    )
    write_eval_status(status_obj)
    log(f"END {stage_name} success records={expected_total} duration_sec={duration:.1f}")


def run_gate(gate_info: dict, status_obj: dict) -> dict:
    gate_dir = Path(gate_info["output_dir"])
    gate_log = GATE_LOG
    gate_log.parent.mkdir(parents=True, exist_ok=True)
    command = gate_info["command"]
    started = now()
    status_obj["gate"] = {"status": "running", "started_at": started, "output_dir": str(gate_dir)}
    write_eval_status(status_obj)
    log(f"START {gate_info['stage']} command={shlex.join(command)}")
    with gate_log.open("ab") as handle:
        handle.write(f"\n[{now()}] gate command={shlex.join(command)}\n".encode("utf-8"))
        handle.flush()
        result = subprocess.run(
            command,
            cwd=str(REPO),
            env=child_env(None),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    report_path = gate_dir / "gate_report.json"
    if result.returncode != 0:
        error = f"gate command failed rc={result.returncode}: {tail_text(gate_log)}"
        status_obj["gate"].update({"status": "failed", "finished_at": now(), "error": error})
        write_eval_status(status_obj)
        raise RuntimeError(error)
    if not report_path.is_file():
        raise RuntimeError(f"gate report missing after command: {report_path}")
    report = read_json(report_path)
    if report.get("expected_split") != "val":
        raise RuntimeError(f"gate report expected_split mismatch: {report.get('expected_split')!r}")
    summary = {
        "status": "success",
        "started_at": started,
        "finished_at": now(),
        "output_dir": str(gate_dir),
        "report_path": str(report_path),
        "markdown_path": str(gate_dir / "gate_report.md"),
        "csv_path": str(gate_dir / "gate_summary.csv"),
        "claim_eligible": bool(report.get("claim_eligible")),
        "gates": {
            name: {
                "passed": bool(gate.get("passed")),
                "base_passed": bool(gate.get("base_passed")),
                "p_value": gate.get("p_value"),
                "holm_p": gate.get("holm_p"),
                "reasons": list(gate.get("reasons") or []),
            }
            for name, gate in (report.get("gates") or {}).items()
        },
    }
    status_obj["gate"] = summary
    write_eval_status(status_obj)
    log(
        "END gate_val success "
        f"claim_eligible={summary['claim_eligible']} "
        f"gates={ {name: item['passed'] for name, item in summary['gates'].items()} }"
    )
    log("locked test splits id_test/ood_test were not run; final freeze manifest was not written")
    return summary


def preflight(jobs: list[dict], gate_info: dict, protocol: dict) -> dict:
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for job in jobs:
        key = f"{job['arm']}@{job['seed']}"
        counts[key][job["task"]] = counts[key].get(job["task"], 0) + 1
    return {
        "protocol_version": protocol.get("protocol_version"),
        "protocol_revision": protocol.get("protocol_revision"),
        "validation_only": True,
        "test_splits_locked": protocol.get("scope", {}).get("test_splits_locked"),
        "eval_stages": len(jobs),
        "gate_inputs": len(gate_info["required_paths"]),
        "gate_output_dir": gate_info["output_dir"],
        "jobs_by_arm_seed": counts,
        "pending_final_checkpoints": len(missing_checkpoints()),
        "stages": [job["stage"] for job in jobs],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    configure_env()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    protocol = validate_protocol()
    jobs, gate_info, gate_config = build_jobs(protocol)
    validate_assets(gate_config, jobs)
    if args.preflight_only:
        print(json.dumps(preflight(jobs, gate_info, protocol), indent=2))
        return 0

    lock_handle = EVAL_LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_handle.close()
        print(f"{now()} eval queue already running (lock {EVAL_LOCK})", flush=True)
        return 1
    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(f"{os.getpid()}\n")
    lock_handle.flush()
    status_obj = {
        "queue": "g4_v3_validation_eval",
        "status": "waiting_for_training",
        "started_at": now(),
        "updated_at": now(),
        "supervisor_pid": os.getpid(),
        "protocol": protocol.get("protocol_version"),
        "eval_stages": len(jobs),
        "jobs": {
            job["stage"]: {
                "status": "pending",
                "arm": job["arm"],
                "seed": job["seed"],
                "task": job["task"],
                "mode": job["mode"],
                "plan_mode": job["plan_mode"],
                "output": job["output"],
                "gate_required": job["gate_required"],
                "started_at": None,
                "finished_at": None,
                "error": None,
            }
            for job in jobs
        },
        "gate": {"status": "pending", "output_dir": gate_info["output_dir"]},
    }
    write_eval_status(status_obj)
    log(
        f"eval queue start pid={os.getpid()} stages={len(jobs)} "
        f"gate_inputs={len(gate_info['required_paths'])} validation_only=true"
    )
    try:
        wait_for_training(status_obj)
        status_obj["status"] = "preparing_shards"
        write_eval_status(status_obj)
        data_paths: dict[str, str] = {}
        for job in jobs:
            task = job["task"]
            if task in data_paths and data_paths[task] != job["data_path"]:
                raise RuntimeError(f"inconsistent data path for task {task}")
            data_paths[task] = job["data_path"]
        metas = {task: ensure_shards(task, data_paths[task]) for task in sorted(data_paths)}
        for task, meta in metas.items():
            if int(meta["num_samples"]) != EXPECTED_TOTAL_SAMPLES:
                raise RuntimeError(
                    f"unexpected validation sample count for {task}: {meta['num_samples']} "
                    f"!= {EXPECTED_TOTAL_SAMPLES}"
                )
        status_obj["status"] = "running_evaluations"
        write_eval_status(status_obj)
        for job in jobs:
            run_job(job, metas[job["task"]], status_obj)
        status_obj["status"] = "running_gate"
        write_eval_status(status_obj)
        run_gate(gate_info, status_obj)
        status_obj["status"] = "success"
        status_obj["finished_at"] = now()
        write_eval_status(status_obj)
        log("G4 validation evaluation queue COMPLETE")
        return 0
    except Exception as exc:
        status_obj["status"] = "failed"
        status_obj["finished_at"] = now()
        status_obj["error"] = f"{type(exc).__name__}: {exc}"
        status_obj["traceback"] = traceback.format_exc()
        write_eval_status(status_obj)
        log(f"G4 validation evaluation queue FAILED: {status_obj['error']}")
        print(traceback.format_exc(), flush=True)
        return 1
    finally:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
