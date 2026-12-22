#!/usr/bin/env python3
"""Audit whether a frozen FDM reward ranks true, copy, no-op and perturbed plans."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiment_pipeline.common import atomic_write_json
from experiment_pipeline.reward_audit import (
    FDMRewardScorer,
    audit_checkpoint_roles,
    audit_metrics,
    run_reward_audit,
    select_audit_samples,
)
from experiment_pipeline.tracking import ExperimentTracker, TrackingSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--reward_model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--policy_model_path", type=str, default=None)
    parser.add_argument("--ref_model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max_samples", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--noop_text", type=str, default="no change")
    parser.add_argument("--frame_token_length", type=int, default=1024)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--variance_epsilon", type=float, default=1e-8)
    parser.add_argument("--allow_failure", action="store_true")
    parser.add_argument("--swanlab_project", type=str, default=None)
    parser.add_argument("--swanlab_mode", type=str, default=None)
    parser.add_argument("--swanlab_run_name", type=str, default=None)
    parser.add_argument("--no_track", action="store_true")
    return parser.parse_args()


def _load_records(dataset_path: Path, max_samples: int, seed: int) -> List[Dict[str, Any]]:
    from datasets import load_from_disk

    dataset = load_from_disk(str(dataset_path))
    if len(dataset) == 0:
        raise ValueError(f"reward audit dataset is empty: {dataset_path}")
    indices = list(range(len(dataset)))
    if max_samples is not None and len(indices) > max_samples:
        ids = dataset["transition_id"] if "transition_id" in dataset.column_names else None
        indices.sort(
            key=lambda index: hashlib.sha256(
                f"{seed}:{ids[index] if ids is not None else index}".encode("utf-8")
            ).hexdigest()
        )
        selected_indices = indices[:max_samples]
        dataset = dataset.select(selected_indices)
    records = [dict(dataset[index]) for index in range(len(dataset))]
    return select_audit_samples(records, max_samples=None, seed=seed)


def main() -> int:
    args = parse_args()
    if args.no_track:
        os.environ["SWIRL_TRACK_MODE"] = "disabled"
    if args.swanlab_project:
        os.environ["SWIRL_TRACK_PROJECT"] = args.swanlab_project
    if args.swanlab_mode:
        os.environ["SWIRL_TRACK_MODE"] = args.swanlab_mode
    if args.swanlab_run_name:
        os.environ["SWIRL_TRACK_RUN_NAME"] = args.swanlab_run_name

    output = args.output or (args.output_dir / "reward_audit.json")
    settings = TrackingSettings.from_env(
        project="swirl-pam-reward-audit",
        run_name=args.swanlab_run_name or f"reward-audit-{args.seed}",
        log_dir=args.output_dir / "tracking",
        job_type="audit",
        tags=["reward-audit"],
    )
    if args.no_track:
        settings.mode = "disabled"
    tracker = ExperimentTracker(settings, config=vars(args))
    try:
        role_audit = audit_checkpoint_roles(
            reward_model_path=args.reward_model_path,
            policy_model_path=args.policy_model_path,
            ref_model_path=args.ref_model_path,
            allow_self_reward=False,
        )
        if not role_audit["passed"]:
            failed = {
                key: value
                for key, value in role_audit["checks"].items()
                if value is False
            }
            raise ValueError(f"checkpoint role separation failed: {failed}")
        from transformers import AutoTokenizer

        tokenizer_path = args.tokenizer_path or args.reward_model_path
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)
        torch_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        from grpo.fdm_reward import FDMActionRewardModule

        reward_module = FDMActionRewardModule(
            model_path=args.reward_model_path,
            tokenizer=tokenizer,
            device=device,
            torch_dtype=torch_dtype,
            frame_token_length=args.frame_token_length,
        )
        scorer = FDMRewardScorer(reward_module)
        records = _load_records(args.dataset_path, args.max_samples, args.seed)
        summary = run_reward_audit(
            records,
            scorer,
            tokenizer,
            max_samples=None,
            seed=args.seed,
            noop_text=args.noop_text,
            batch_size=args.batch_size,
            bootstrap=args.bootstrap,
            variance_epsilon=args.variance_epsilon,
            output_dir=args.output_dir,
            role_audit=role_audit,
            config={
                "dataset_path": str(args.dataset_path),
                "reward_model_path": args.reward_model_path,
                "policy_model_path": args.policy_model_path,
                "ref_model_path": args.ref_model_path,
                "device": str(device),
                "torch_dtype": str(torch_dtype),
            },
        )
        summary["outputs"]["summary"] = str(output)
        if output != args.output_dir / "reward_audit.json":
            atomic_write_json(output, summary)
        metrics = audit_metrics(summary)
        tracker.log(metrics)
        tracker.finish("success")
        print(
            json.dumps(
                {
                    "passed": summary["passed"],
                    "reward_checks_passed": summary["reward_checks_passed"],
                    "num_samples": summary["dataset"]["num_selected"],
                    "checks": summary["checks"],
                    "reasons": summary["reasons"],
                    "output": str(output),
                    "records": summary["outputs"]["records"],
                },
                indent=2,
            )
        )
        return 0 if summary["passed"] or args.allow_failure else 1
    except Exception as exc:
        tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
