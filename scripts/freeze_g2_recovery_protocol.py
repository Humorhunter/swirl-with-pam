#!/usr/bin/env python3
"""Freeze a disjoint validation-only G2 recovery audit subset and protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets import load_from_disk
from data.split_guard import assert_not_test_split_path
from evaluation.trajectory.plan_controls import (
    STATIC_NOOP_ACTION,
    is_schema_valid_action,
)
from experiment_pipeline.common import atomic_write_json, utc_now
from experiment_pipeline.reward_audit import select_audit_samples

PROTOCOL_VERSION = "g2_recovery_v1"
DEFAULT_SEED = 20261227
DEFAULT_SAMPLES = 128
DEFAULT_BOOTSTRAP = 2000


def _load_old_transition_ids(paths: List[Path]) -> Set[str]:
    old: Set[str] = set()
    for path in paths:
        summary = json.loads(path.read_text())
        transition_ids = summary.get("dataset", {}).get("transition_ids", [])
        if not transition_ids and summary.get("kind") == "g2_recovery_protocol":
            transition_ids = summary.get("selected_transition_ids", [])
        if not transition_ids:
            raise ValueError(f"old audit summary has no transition_ids: {path}")
        old.update(str(x) for x in transition_ids)
    return old


def _load_prior_manifest_runs(paths: List[Path]) -> Set[str]:
    runs: Set[str] = set()
    for path in paths:
        manifest = json.loads(path.read_text())
        if manifest.get("kind") != "g2_recovery_protocol":
            raise ValueError(f"prior manifest is not a G2 protocol: {path}")
        runs.update(str(x) for x in manifest.get("selected_run_ids", []))
    return runs


def _exclude_degenerate_transitions(
    rows: List[Dict[str, Any]], *, noop_text: str
) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for row in rows:
        future = [str(x) for x in row.get("future_actions", [])]
        past = [str(x) for x in row.get("past_actions", [])]
        if len(future) < 2:
            continue
        if any(action == str(noop_text) for action in future):
            continue
        if any(not is_schema_valid_action(action) for action in future):
            continue
        if past and future == [str(past[-1])] * len(future):
            continue
        kept.append(row)
    return kept


def freeze_protocol(
    dataset_path: Path,
    old_audit_paths: List[Path],
    output: Path,
    *,
    seed: int = DEFAULT_SEED,
    num_samples: int = DEFAULT_SAMPLES,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    protocol_version: str = PROTOCOL_VERSION,
    noop_text: str = "no change",
    perturbation_replacement: str = "noop",
    criterion_mode: str = "strict",
    nested_win_rate_threshold: float = 0.50,
    nested_chain_win_rate_threshold: float = 0.50,
    require_schema_valid_actions: bool = False,
    prior_manifests: List[Path] = (),
    one_per_run: bool = False,
    exclude_degenerate: bool = False,
    intervention: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    assert_not_test_split_path(str(dataset_path))
    dataset = load_from_disk(str(dataset_path))
    if "split" not in dataset.column_names or any(
        str(split) != "val" for split in dataset["split"]
    ):
        raise ValueError("G2 recovery protocol must use validation split only")
    if any(str(path).find("test") >= 0 for path in []):
        raise ValueError("unreachable")

    old_ids = _load_old_transition_ids(list(old_audit_paths) + list(prior_manifests))
    prior_runs = _load_prior_manifest_runs(list(prior_manifests))
    by_transition = {str(row["transition_id"]): dict(row) for row in dataset}
    missing_old = sorted(old_ids - set(by_transition))
    if missing_old:
        raise ValueError(f"old audit ids missing from validation dataset: {missing_old[:3]}")
    old_runs = {str(by_transition[tid]["run_id"]) for tid in old_ids} | prior_runs
    eligible = [
        by_transition[tid]
        for tid in by_transition
        if str(by_transition[tid]["run_id"]) not in old_runs
        and tid not in old_ids
    ]
    if exclude_degenerate:
        eligible = _exclude_degenerate_transitions(eligible, noop_text=noop_text)
    if one_per_run:
        eligible_by_run: Dict[str, List[Dict[str, Any]]] = {}
        for row in eligible:
            eligible_by_run.setdefault(str(row["run_id"]), []).append(row)
        ranked_runs = sorted(
            eligible_by_run,
            key=lambda run_id: hashlib.sha256(
                f"{int(seed)}:run:{run_id}".encode("utf-8")
            ).hexdigest(),
        )
        if len(ranked_runs) < int(num_samples):
            raise ValueError(
                f"only {len(ranked_runs)} eligible validation runs for "
                f"{num_samples} one-per-run samples"
            )
        selected = []
        for run_id in ranked_runs[: int(num_samples)]:
            run_rows = select_audit_samples(
                eligible_by_run[run_id], max_samples=1, seed=int(seed)
            )
            selected.extend(run_rows)
        selection_rule = (
            "exclude every run_id/transition_id in old E11/E14 audits and prior "
            "G2 protocols; optionally exclude degenerate/all-noop/copy-identical; "
            f"rank eligible runs by sha256('{int(seed)}:run:run_id') and take first "
            f"{int(num_samples)}; inside each run select the transition with minimum "
            f"sha256('{int(seed)}:transition_id')"
        )
    else:
        if len(eligible) < int(num_samples):
            raise ValueError(
                f"only {len(eligible)} eligible validation transitions for {num_samples} samples"
            )
        selected = select_audit_samples(
            eligible, max_samples=int(num_samples), seed=int(seed)
        )
        selection_rule = (
            "exclude every run_id and transition_id appearing in the old E11/E14 "
            f"audit summaries and prior G2 protocols; sort remaining validation "
            f"transitions by sha256('{int(seed)}:transition_id'); take first {int(num_samples)}"
        )
    selected_ids = [str(row["transition_id"]) for row in selected]
    selected_runs = [str(row["run_id"]) for row in selected]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("duplicate transition ids in selected recovery subset")
    if set(selected_runs) & old_runs:
        raise ValueError("recovery subset overlaps previously inspected runs")
    if set(selected_ids) & old_ids:
        raise ValueError("recovery subset overlaps previously inspected transitions")

    selected_sha256 = hashlib.sha256(
        json.dumps(selected_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if perturbation_replacement not in {"noop", "distractor"}:
        raise ValueError(
            f"unknown perturbation_replacement: {perturbation_replacement!r}"
        )
    if criterion_mode == "proportional":
        gate_criteria = [
            "all_scores_finite",
            "true > copy,noop,shuffled,length_matched means",
            "paired cluster-bootstrap 95% CI lower bound > 0 for true minus each baseline",
            "true score std > 1e-8",
            "nested perturbations available, distinct, and true mean > both corrupted means",
            "mean(perturb_1 - perturb_2) > 0",
            f"perturb_1 > perturb_2 on at least {float(nested_win_rate_threshold):.2f} of paired transitions",
            f"true > perturb_1 > perturb_2 chain on at least {float(nested_chain_win_rate_threshold):.2f} of paired transitions",
            "all plan actions are schema-valid JSON actions",
            "reward checkpoint distinct from policy and ref checkpoints",
            "all three recovered FDM seeds pass common safety/control checks",
            "at least two of three recovered FDM seeds pass nested ordering checks (majority-seed gate)",
        ]
    else:
        gate_criteria = [
            "all_scores_finite",
            "true > copy,noop,shuffled,length_matched means",
            "paired cluster-bootstrap 95% CI lower bound > 0 for true minus each baseline",
            "true score std > 1e-8",
            "nested perturbations available, distinct, and true > perturb_1 > perturb_2 means",
            "reward checkpoint distinct from policy and ref checkpoints",
            "all three recovered FDM seeds must pass independently",
        ]
    manifest: Dict[str, Any] = {
        "kind": "g2_recovery_protocol",
        "protocol_version": protocol_version,
        "frozen_at": utc_now(),
        "source_dataset": str(dataset_path.resolve()),
        "source_dataset_size": len(dataset),
        "selection_rule": selection_rule,
        "seed": int(seed),
        "num_samples": int(num_samples),
        "num_unique_runs": len(set(selected_runs)),
        "bootstrap": int(bootstrap),
        "batch_size": 1,
        "noop_text": str(noop_text),
        "noop_is_schema_valid_json": bool(is_schema_valid_action(noop_text)),
        "require_schema_valid_actions": bool(require_schema_valid_actions),
        "criterion_mode": criterion_mode,
        "nested_win_rate_threshold": float(nested_win_rate_threshold),
        "nested_chain_win_rate_threshold": float(
            nested_chain_win_rate_threshold
        ),
        "min_passing_seeds": 2 if criterion_mode == "proportional" else 3,
        "variance_epsilon": 1e-8,
        "perturbation_mode": "nested",
        "perturbation_replacement": perturbation_replacement,
        "perturbation_definitions": {
            "legacy_bug": (
                "Old perturb_1 corrupted the last action and perturb_2 corrupted "
                "the first action; both corrupt one of two actions, so perturb_1 > "
                "perturb_2 was not a severity ordering."
            ),
            "nested_perturb_1": (
                "replace the final future action with noop_text"
                if perturbation_replacement == "noop"
                else "replace the final future action with a schema-valid wrong "
                "distractor action from another run (length-matched)"
            ),
            "nested_perturb_2": (
                "replace the final two future actions with noop_text; for N=2 this "
                "equals the all-no-op content"
                if perturbation_replacement == "noop"
                else "replace the final two future actions with schema-valid wrong "
                "distractor actions from other runs (same final action as perturb_1)"
            ),
        },
        "gate_criteria": gate_criteria,
        "legacy_perturbation_reporting": (
            "the old E14 perturbation ordering is reported separately on the same "
            "subset after the primary nested audit; it is not used to tune the intervention"
        ),
        "intervention": intervention
        if intervention is not None
        else {
            "name": "frozen_sft_plus_action_contrastive_auxiliary_fdm_objective",
            "initialization": "existing sft_fdm_s{42,43,44}/final",
            "train_split": "c3n2 trajectory_fdm train only",
            "pair_builder": "scripts/build_fdm_contrastive_pairs.py",
            "objective": (
                "CE_true + weight*ReLU(margin - (CE_corrupted - stopgrad(CE_true))); "
                "stop-gradient applied to the positive CE inside the hinge; "
                "positive and corrupted rows are adjacent grad-accum micro-batches"
            ),
            "contrastive_weight": 1.0,
            "contrastive_margin": 0.03,
            "optimizer_steps": 792,
            "per_rank_micro_batch": 1,
            "gradient_accumulation": 2,
            "world_size": 8,
            "lr": 2e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.03,
            "max_grad_norm": 1.0,
            "max_length": 8192,
            "seeds": [42, 43, 44],
            "negative_control_mixture": [
                "copy",
                "noop",
                "shuffled",
                "shuffled",
                "length_matched",
                "length_matched",
                "perturb_last",
                "perturb_first",
            ],
            "pair_build_seed": 20261227,
            "fixed_budget_no_early_stopping": True,
        },
        "excluded_old_audit_paths": [str(path.resolve()) for path in old_audit_paths],
        "excluded_prior_manifest_paths": [
            str(path.resolve()) for path in prior_manifests
        ],
        "excluded_old_transition_count": len(old_ids),
        "excluded_old_run_count": len(old_runs),
        "eligible_transition_count": len(eligible),
        "eligible_run_count": len({str(row["run_id"]) for row in eligible}),
        "selected_transition_ids": selected_ids,
        "selected_run_ids": selected_runs,
        "selected_unique_run_count": len(set(selected_runs)),
        "selected_transition_ids_sha256": selected_sha256,
    }
    atomic_write_json(output, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--old_audit", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior_manifest", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--protocol_version", type=str, default=PROTOCOL_VERSION)
    parser.add_argument("--noop_text", type=str, default="no change")
    parser.add_argument(
        "--valid_json_controls",
        action="store_true",
        help="use canonical schema-valid static JSON action as noop_text",
    )
    parser.add_argument(
        "--criterion_mode", choices=["strict", "proportional"], default="strict"
    )
    parser.add_argument(
        "--perturbation_replacement",
        choices=["noop", "distractor"],
        default="noop",
    )
    parser.add_argument("--nested_win_rate_threshold", type=float, default=0.50)
    parser.add_argument("--nested_chain_win_rate_threshold", type=float, default=0.50)
    parser.add_argument("--one_per_run", action="store_true")
    parser.add_argument("--exclude_degenerate", action="store_true")
    parser.add_argument(
        "--intervention_config",
        type=Path,
        default=None,
        help="Optional JSON object describing the frozen intervention for the manifest",
    )
    args = parser.parse_args()
    noop_text = STATIC_NOOP_ACTION if args.valid_json_controls else args.noop_text
    intervention = None
    if args.intervention_config is not None:
        intervention = json.loads(args.intervention_config.read_text())
        if not isinstance(intervention, dict):
            raise ValueError("intervention config must be a JSON object")
    manifest = freeze_protocol(
        args.dataset_path,
        args.old_audit,
        args.output,
        seed=args.seed,
        num_samples=args.num_samples,
        bootstrap=args.bootstrap,
        protocol_version=args.protocol_version,
        noop_text=noop_text,
        perturbation_replacement=args.perturbation_replacement,
        criterion_mode=args.criterion_mode,
        nested_win_rate_threshold=args.nested_win_rate_threshold,
        nested_chain_win_rate_threshold=args.nested_chain_win_rate_threshold,
        require_schema_valid_actions=args.valid_json_controls,
        prior_manifests=args.prior_manifest,
        one_per_run=args.one_per_run,
        exclude_degenerate=args.exclude_degenerate,
        intervention=intervention,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "protocol_version": manifest["protocol_version"],
                "num_samples": manifest["num_samples"],
                "unique_runs": manifest["selected_unique_run_count"],
                "eligible": manifest["eligible_transition_count"],
                "sha256": manifest["selected_transition_ids_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
