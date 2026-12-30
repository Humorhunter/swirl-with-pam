#!/usr/bin/env python3
"""Audit a G2 recovery checkpoint on the frozen disjoint validation subset."""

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

from datasets import load_from_disk
from data.split_guard import assert_not_test_split_path
from experiment_pipeline.common import atomic_write_json, utc_now
from experiment_pipeline.reward_audit import (
    FDMRewardScorer,
    audit_checkpoint_roles,
    run_reward_audit,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reward_model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--policy_model_path", type=str, required=True)
    parser.add_argument("--ref_model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--legacy_perturbation_dir", type=Path, default=None)
    return parser.parse_args()


def _manifest_records(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    dataset_path = Path(manifest["source_dataset"])
    assert_not_test_split_path(str(dataset_path))
    dataset = load_from_disk(str(dataset_path))
    by_id = {str(row["transition_id"]): dict(row) for row in dataset}
    selected_ids = [str(x) for x in manifest["selected_transition_ids"]]
    digest = hashlib.sha256(
        json.dumps(selected_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if digest != manifest.get("selected_transition_ids_sha256"):
        raise ValueError("manifest selected_transition_ids hash mismatch")
    missing = [tid for tid in selected_ids if tid not in by_id]
    if missing:
        raise ValueError(f"manifest ids missing from validation dataset: {missing[:3]}")
    records = [by_id[tid] for tid in selected_ids]
    if any(str(row.get("split")) != "val" for row in records):
        raise ValueError("manifest records are not all validation split")
    expected_runs = [str(x) for x in manifest["selected_run_ids"]]
    if [str(row["run_id"]) for row in records] != expected_runs:
        raise ValueError("manifest run_id order mismatch")
    return records


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("kind") != "g2_recovery_protocol":
        raise ValueError("not a G2 recovery protocol manifest")
    records = _manifest_records(manifest)
    role_audit = audit_checkpoint_roles(
        reward_model_path=args.reward_model_path,
        policy_model_path=args.policy_model_path,
        ref_model_path=args.ref_model_path,
        allow_self_reward=False,
    )
    if not role_audit["passed"]:
        raise ValueError(f"checkpoint role separation failed: {role_audit}")

    from transformers import AutoTokenizer
    from grpo.fdm_reward import FDMActionRewardModule

    tokenizer_path = args.tokenizer_path or args.reward_model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    reward_module = FDMActionRewardModule(
        model_path=args.reward_model_path,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=torch_dtype,
    )
    scorer = FDMRewardScorer(reward_module)
    common_config: Dict[str, Any] = {
        "protocol_manifest": str(args.manifest),
        "protocol_version": manifest.get("protocol_version"),
        "reward_model_path": args.reward_model_path,
        "policy_model_path": args.policy_model_path,
        "ref_model_path": args.ref_model_path,
        "device": str(device),
        "torch_dtype": str(torch_dtype),
        "audit_timestamp": utc_now(),
    }
    summary = run_reward_audit(
        records,
        scorer,
        tokenizer,
        max_samples=None,
        seed=int(manifest["seed"]),
        noop_text=str(manifest.get("noop_text", "no change")),
        batch_size=int(manifest.get("batch_size", 1)),
        bootstrap=int(manifest.get("bootstrap", 2000)),
        variance_epsilon=float(manifest.get("variance_epsilon", 1e-8)),
        output_dir=args.output_dir,
        role_audit=role_audit,
        config=common_config,
        perturbation_mode="nested",
        perturbation_replacement=str(
            manifest.get("perturbation_replacement", "noop")
        ),
        criterion_mode=str(manifest.get("criterion_mode", "strict")),
        nested_win_rate_threshold=float(
            manifest.get("nested_win_rate_threshold", 0.50)
        ),
        nested_chain_win_rate_threshold=float(
            manifest.get("nested_chain_win_rate_threshold", 0.50)
        ),
        require_schema_valid_actions=bool(
            manifest.get("require_schema_valid_actions", False)
        ),
    )
    primary_hash = hashlib.sha256(
        json.dumps(
            {
                "passed": summary["passed"],
                "checks": summary["checks"],
                "variants": summary["variants"],
                "paired_deltas": summary["paired_deltas_true_minus_variant"],
                "nested_ordering": summary["nested_ordering"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if args.legacy_perturbation_dir is not None:
        legacy = run_reward_audit(
            records,
            scorer,
            tokenizer,
            max_samples=None,
            seed=int(manifest["seed"]),
            noop_text=str(manifest.get("noop_text", "no change")),
            batch_size=int(manifest.get("batch_size", 1)),
            bootstrap=int(manifest.get("bootstrap", 2000)),
            variance_epsilon=float(manifest.get("variance_epsilon", 1e-8)),
            output_dir=args.legacy_perturbation_dir,
            role_audit=role_audit,
            config={**common_config, "secondary_report_only": True},
            perturbation_mode="legacy",
        )
        legacy_summary = {
            "passed": legacy["passed"],
            "checks": legacy["checks"],
            "variants": legacy["variants"],
            "paired_deltas_true_minus_variant": legacy[
                "paired_deltas_true_minus_variant"
            ],
            "reasons": legacy["reasons"],
        }
        atomic_write_json(
            args.legacy_perturbation_dir / "legacy_perturbation_summary.json",
            legacy_summary,
        )
    print(
        json.dumps(
            {
                "passed": summary["passed"],
                "reward_checks_passed": summary["reward_checks_passed"],
                "num_samples": summary["dataset"]["num_selected"],
                "checks": summary["checks"],
                "nested_ordering": summary["nested_ordering"],
                "reasons": summary["reasons"],
                "summary": str(args.output_dir / "reward_audit.json"),
                "protocol": manifest.get("protocol_version"),
                "protocol_hash": primary_hash,
            },
            indent=2,
        )
    )
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
