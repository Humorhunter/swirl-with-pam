"""Reward-validity audit for action-conditioned FDM reward on held-out plans."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from evaluation.trajectory.plan_controls import (
    BASELINE_VARIANTS,
    PERTURBATION_VARIANTS,
    PLAN_VARIANTS,
    SCORED_PLAN_VARIANTS,
    invalid_plan_actions,
    make_variant_plans,
)

from .common import append_jsonl, atomic_write_json, json_safe, utc_now
from .metrics import cluster_bootstrap_ci, paired_delta_summary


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


def encode_plan(tokenizer, actions: Sequence[str]) -> torch.Tensor:
    text = "  ".join(str(action) for action in actions)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor(list(ids), dtype=torch.long)


def select_audit_samples(
    records: Sequence[Mapping[str, Any]],
    *,
    max_samples: Optional[int],
    seed: int,
) -> List[Dict[str, Any]]:
    def key(record: Mapping[str, Any]) -> str:
        transition = record.get("transition_id", "")
        return hashlib.sha256(f"{seed}:{transition}".encode("utf-8")).hexdigest()

    ordered = sorted((dict(record) for record in records), key=key)
    if max_samples is not None:
        ordered = ordered[: int(max_samples)]
    return ordered


class FDMRewardScorer:
    def __init__(self, reward_module):
        self.reward_module = reward_module

    def score(
        self,
        completions: Sequence[torch.Tensor],
        metadata: Sequence[Mapping[str, Any]],
    ) -> torch.Tensor:
        batch = {
            "completions": [completion.long() for completion in completions],
            "frame_image_ids": [
                torch.tensor(_to_list(meta["frame_image_ids"]), dtype=torch.long)
                for meta in metadata
            ],
            "future_image_ids": [
                torch.tensor(_to_list(meta["future_image_ids"]), dtype=torch.long)
                for meta in metadata
            ],
            "num_past_frames": [int(meta["num_past_frames"]) for meta in metadata],
            "num_future_frames": [int(meta["num_future_frames"]) for meta in metadata],
            "past_actions": [
                [str(action) for action in _to_list(meta.get("past_actions"))]
                for meta in metadata
            ],
        }
        return self.reward_module(**batch)


def _to_scores(values: Any, expected: int) -> List[Any]:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    else:
        values = list(values)
    if expected == 1 and isinstance(values, (int, float)):
        values = [values]
    if not isinstance(values, list) or len(values) != expected:
        raise ValueError(
            f"scorer returned {len(values) if isinstance(values, list) else type(values)} "
            f"scores for {expected} samples"
        )
    return values


def audit_checkpoint_roles(
    *,
    reward_model_path: Optional[str],
    policy_model_path: Optional[str] = None,
    ref_model_path: Optional[str] = None,
    allow_self_reward: bool = False,
) -> Dict[str, Any]:
    def normalized(path: Optional[str]) -> Optional[str]:
        if not path:
            return None
        return os.path.realpath(os.path.abspath(str(path)))

    reward = normalized(reward_model_path)
    policy = normalized(policy_model_path)
    reference = normalized(ref_model_path)
    reward_required = reward_model_path is not None and bool(str(reward_model_path).strip())
    checks: Dict[str, Optional[bool]] = {
        "reward_model_provided": reward_required,
        "reward_exists": Path(str(reward_model_path)).exists()
        if reward_required
        else False,
        "reward_distinct_from_policy": None if policy is None else reward != policy,
        "reward_distinct_from_ref": None if reference is None else reward != reference,
        "policy_may_equal_ref": True,
    }
    gate_checks = [
        checks["reward_model_provided"],
        checks["reward_exists"],
        checks["reward_distinct_from_policy"],
        checks["reward_distinct_from_ref"],
    ]
    passed = all(check is not False for check in gate_checks) and not allow_self_reward
    return {
        "reward_model_path": reward_model_path,
        "policy_model_path": policy_model_path,
        "ref_model_path": ref_model_path,
        "allow_self_reward": bool(allow_self_reward),
        "checks": checks,
        "passed": bool(passed),
    }


def _variant_stats(scores: Sequence[Any]) -> Dict[str, Any]:
    finite = [
        float(value)
        for value in scores
        if value is not None and math.isfinite(float(value))
    ]
    return {
        "num_samples": len(scores),
        "finite_count": len(finite),
        "finite_rate": len(finite) / len(scores) if scores else 0.0,
        "mean": statistics.fmean(finite) if finite else None,
        "std": statistics.pstdev(finite) if len(finite) > 1 else 0.0 if finite else None,
        "median": statistics.median(finite) if finite else None,
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
    }


def run_reward_audit(
    records: Sequence[Mapping[str, Any]],
    scorer: Any,
    tokenizer,
    *,
    max_samples: Optional[int] = 64,
    seed: int = 42,
    noop_text: str = "no change",
    batch_size: int = 8,
    bootstrap: int = 1000,
    variance_epsilon: float = 1e-8,
    output_dir: str | Path,
    role_audit: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    perturbation_mode: str = "legacy",
    perturbation_replacement: str = "noop",
    criterion_mode: str = "strict",
    nested_win_rate_threshold: float = 0.50,
    nested_chain_win_rate_threshold: float = 0.50,
    require_schema_valid_actions: bool = False,
) -> Dict[str, Any]:
    if perturbation_mode not in {"legacy", "nested"}:
        raise ValueError(f"unknown perturbation_mode: {perturbation_mode!r}")
    if perturbation_replacement not in {"noop", "distractor"}:
        raise ValueError(
            f"unknown perturbation_replacement: {perturbation_replacement!r}"
        )
    if criterion_mode not in {"strict", "proportional"}:
        raise ValueError(f"unknown criterion_mode: {criterion_mode!r}")
    if not 0.0 < float(nested_win_rate_threshold) <= 1.0:
        raise ValueError("nested_win_rate_threshold must be in (0, 1]")
    if not 0.0 < float(nested_chain_win_rate_threshold) <= 1.0:
        raise ValueError("nested_chain_win_rate_threshold must be in (0, 1]")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_audit_samples(records, max_samples=max_samples, seed=seed)
    if not selected:
        raise ValueError("reward audit needs at least one sample")
    records_path = output_dir / "reward_audit_records.jsonl"
    if records_path.exists():
        records_path.unlink()
    plans_per_sample: List[Dict[str, List[str]]] = []
    variant_available = set(SCORED_PLAN_VARIANTS)
    for sample in selected:
        future = [str(x) for x in _to_list(sample.get("future_actions"))]
        if len(future) < 2:
            variant_available -= {"perturb_1", "perturb_2"}
        plans = make_variant_plans(
            sample,
            plan_bank=selected,
            noop_text=noop_text,
            seed=seed,
            tokenizer=tokenizer,
            nested_perturbations=(perturbation_mode == "nested"),
            perturbation_replacement=perturbation_replacement,
        )
        plans_per_sample.append(plans)

    schema_invalid = [
        action for plans in plans_per_sample for action in invalid_plan_actions(plans)
    ]

    variants = [
        variant for variant in SCORED_PLAN_VARIANTS if variant in variant_available
    ]
    scores: Dict[str, List[Optional[float]]] = {
        variant: [None] * len(selected) for variant in variants
    }
    for variant in variants:
        for start in range(0, len(selected), max(1, int(batch_size))):
            stop = min(start + max(1, int(batch_size)), len(selected))
            completions = []
            metadata = []
            for index in range(start, stop):
                sample = selected[index]
                plan = plans_per_sample[index][variant]
                completion = encode_plan(tokenizer, plan)
                completions.append(completion)
                metadata.append(
                    {
                        **sample,
                        "variant": variant,
                        "plan_text": "  ".join(plan),
                        "plan_actions": list(plan),
                    }
                )
            raw_scores = _to_scores(scorer.score(completions, metadata), stop - start)
            for offset, raw in enumerate(raw_scores):
                index = start + offset
                if raw is None:
                    value = None
                else:
                    numeric = float(raw)
                    value = numeric if math.isfinite(numeric) else None
                scores[variant][index] = value
                append_jsonl(
                    records_path,
                    {
                        "timestamp": utc_now(),
                        "transition_id": selected[index].get("transition_id"),
                        "run_id": selected[index].get("run_id"),
                        "variant": variant,
                        "plan_text": metadata[offset]["plan_text"],
                        "score": value,
                    },
                )

    run_ids = [str(sample.get("run_id", sample.get("transition_id", index))) for index, sample in enumerate(selected)]
    true_scores = scores["true"]
    variant_summary: Dict[str, Any] = {}
    paired_summary: Dict[str, Any] = {}
    for variant in variants:
        variant_summary[variant] = _variant_stats(scores[variant])
    for variant in variants:
        if variant == "true":
            continue
        paired: Dict[str, Any] = {}
        valid_indices = [
            index
            for index in range(len(selected))
            if true_scores[index] is not None and scores[variant][index] is not None
        ]
        paired["num_paired"] = len(valid_indices)
        if valid_indices:
            cand = [float(true_scores[index]) for index in valid_indices]
            base = [float(scores[variant][index]) for index in valid_indices]
            labels = [run_ids[index] for index in valid_indices]
            paired.update(
                paired_delta_summary(
                    cand,
                    base,
                    labels,
                    samples=bootstrap,
                    seed=seed,
                )
            )
        else:
            paired.update(
                {
                    "mean": None,
                    "ci_low": None,
                    "ci_high": None,
                    "win_rate": None,
                    "candidate_mean": None,
                    "baseline_mean": None,
                }
            )
        paired_summary[variant] = paired

    checks: Dict[str, bool] = {}
    reasons: List[str] = []
    all_values = [value for variant in variants for value in scores[variant]]
    all_finite = all(value is not None for value in all_values)
    checks["all_scores_finite"] = bool(all_finite)
    if not all_finite:
        reasons.append("non-finite or missing reward scores")
    if require_schema_valid_actions:
        checks["all_plan_actions_schema_valid"] = not schema_invalid
        if schema_invalid:
            reasons.append(
                f"{len(schema_invalid)} plan actions are not schema-valid JSON: "
                f"{schema_invalid[:2]}"
            )
    true_stats = variant_summary["true"]
    true_mean = true_stats["mean"]
    for baseline in BASELINE_VARIANTS:
        if baseline not in variant_summary:
            continue
        base_mean = variant_summary[baseline]["mean"]
        higher = (
            true_mean is not None and base_mean is not None and true_mean > base_mean
        )
        ci_low = paired_summary.get(baseline, {}).get("ci_low")
        checks[f"true_gt_{baseline}_mean"] = bool(higher)
        checks[f"true_gt_{baseline}_ci_low_gt_zero"] = bool(
            ci_low is not None and ci_low > 0
        )
        if not higher:
            reasons.append(f"true mean not greater than {baseline}")
        if ci_low is None or ci_low <= 0:
            reasons.append(f"true - {baseline} CI lower bound not above zero")
    variance_ok = true_stats["std"] is not None and true_stats["std"] > variance_epsilon
    checks["score_variance_nonzero"] = bool(variance_ok)
    if not variance_ok:
        reasons.append("true-plan score variance is zero or non-finite")
    perturbations_available = all(
        variant in variant_summary for variant in PERTURBATION_VARIANTS
    )
    checks["perturbations_available"] = bool(perturbations_available)
    nested_ordering: Dict[str, Any] = {
        "num_paired": 0,
        "perturb_1_gt_perturb_2_wins": 0,
        "perturb_1_gt_perturb_2_win_rate": None,
        "chain_true_gt_perturb_1_gt_perturb_2_wins": 0,
        "chain_true_gt_perturb_1_gt_perturb_2_win_rate": None,
        "mean_perturb_1_minus_perturb_2": None,
        "paired_perturb_1_minus_perturb_2": None,
    }
    if not perturbations_available:
        reasons.append("need at least two future actions for perturbation levels")
    else:
        p1_mean = variant_summary["perturb_1"]["mean"]
        p2_mean = variant_summary["perturb_2"]["mean"]
        distinct_plans = all(
            plans["true"] != plans["perturb_1"] != plans["perturb_2"]
            and plans["true"] != plans["perturb_2"]
            for plans in plans_per_sample
        )
        checks["perturbation_plans_distinct"] = bool(distinct_plans)
        checks["monotonic_true_gt_perturb_1"] = bool(
            true_mean is not None and p1_mean is not None and true_mean > p1_mean
        )
        checks["monotonic_perturb_1_gt_perturb_2"] = bool(
            p1_mean is not None and p2_mean is not None and p1_mean > p2_mean
        )
        checks["monotonic_true_gt_perturb_2"] = bool(
            true_mean is not None and p2_mean is not None and true_mean > p2_mean
        )
        if not distinct_plans:
            reasons.append("perturbation plans are not distinct from true plan")
        paired_indices = [
            index
            for index in range(len(selected))
            if scores["true"][index] is not None
            and scores["perturb_1"][index] is not None
            and scores["perturb_2"][index] is not None
        ]
        if paired_indices:
            true_values = [float(scores["true"][i]) for i in paired_indices]
            p1_values = [float(scores["perturb_1"][i]) for i in paired_indices]
            p2_values = [float(scores["perturb_2"][i]) for i in paired_indices]
            paired_labels = [run_ids[i] for i in paired_indices]
            p1_gt_p2 = [a > b for a, b in zip(p1_values, p2_values)]
            chain = [
                t > a > b for t, a, b in zip(true_values, p1_values, p2_values)
            ]
            nested_ordering = {
                "num_paired": len(paired_indices),
                "perturb_1_gt_perturb_2_wins": sum(p1_gt_p2),
                "perturb_1_gt_perturb_2_win_rate": sum(p1_gt_p2)
                / len(paired_indices),
                "chain_true_gt_perturb_1_gt_perturb_2_wins": sum(chain),
                "chain_true_gt_perturb_1_gt_perturb_2_win_rate": sum(chain)
                / len(paired_indices),
                "mean_perturb_1_minus_perturb_2": sum(
                    a - b for a, b in zip(p1_values, p2_values)
                )
                / len(paired_indices),
                "paired_perturb_1_minus_perturb_2": paired_delta_summary(
                    p1_values,
                    p2_values,
                    paired_labels,
                    samples=bootstrap,
                    seed=seed,
                ),
            }
        if criterion_mode == "proportional":
            # Relax the brittle all-transition point-order check: require a
            # majority of paired transitions to respect each nested ordering.
            checks["monotonic_true_gt_perturb_1"] = bool(
                true_mean is not None
                and p1_mean is not None
                and true_mean > p1_mean
            )
            checks["monotonic_true_gt_perturb_2"] = bool(
                true_mean is not None
                and p2_mean is not None
                and true_mean > p2_mean
            )
            checks["nested_mean_perturb_1_gt_perturb_2"] = bool(
                nested_ordering["mean_perturb_1_minus_perturb_2"] is not None
                and nested_ordering["mean_perturb_1_minus_perturb_2"] > 0.0
            )
            checks["nested_p1_gt_p2_win_rate_ge_threshold"] = bool(
                nested_ordering["perturb_1_gt_perturb_2_win_rate"] is not None
                and nested_ordering["perturb_1_gt_perturb_2_win_rate"]
                >= float(nested_win_rate_threshold)
            )
            checks["nested_chain_win_rate_ge_threshold"] = bool(
                nested_ordering[
                    "chain_true_gt_perturb_1_gt_perturb_2_win_rate"
                ]
                is not None
                and nested_ordering[
                    "chain_true_gt_perturb_1_gt_perturb_2_win_rate"
                ]
                >= float(nested_chain_win_rate_threshold)
            )
            checks.pop("monotonic_perturb_1_gt_perturb_2", None)
            if not checks["monotonic_true_gt_perturb_1"] or not checks[
                "monotonic_true_gt_perturb_2"
            ]:
                reasons.append(
                    "true-plan mean is not above both nested corrupted plans"
                )
            if not checks["nested_mean_perturb_1_gt_perturb_2"]:
                reasons.append(
                    "mean perturb_1 - perturb_2 delta is not positive"
                )
            if not checks["nested_p1_gt_p2_win_rate_ge_threshold"]:
                reasons.append(
                    "perturb_1 > perturb_2 transition win rate below threshold "
                    f"({nested_win_rate_threshold:.2f})"
                )
            if not checks["nested_chain_win_rate_ge_threshold"]:
                reasons.append(
                    "true > perturb_1 > perturb_2 chain win rate below threshold "
                    f"({nested_chain_win_rate_threshold:.2f})"
                )
        else:
            if not (
                checks["monotonic_true_gt_perturb_1"]
                and checks["monotonic_perturb_1_gt_perturb_2"]
                and checks["monotonic_true_gt_perturb_2"]
            ):
                reasons.append(
                    "reward does not decrease monotonically across perturbations"
                )
    role_result = dict(role_audit) if role_audit is not None else None
    if role_result is not None and not role_result.get("passed", False):
        reasons.append("reward/reference/policy checkpoint separation failed")
    reward_passed = all(checks.values())
    passed = reward_passed and (role_result is None or bool(role_result.get("passed")))
    summary = {
        "kind": "reward_validity_audit",
        "created_at": utc_now(),
        "config": json_safe(
            {
                "max_samples": max_samples,
                "seed": seed,
                "noop_text": noop_text,
                "batch_size": batch_size,
                "bootstrap": bootstrap,
                "variance_epsilon": variance_epsilon,
                "perturbation_mode": perturbation_mode,
                "perturbation_replacement": perturbation_replacement,
                "criterion_mode": criterion_mode,
                "nested_win_rate_threshold": float(nested_win_rate_threshold),
                "nested_chain_win_rate_threshold": float(
                    nested_chain_win_rate_threshold
                ),
                "require_schema_valid_actions": bool(require_schema_valid_actions),
                **(dict(config) if config else {}),
            }
        ),
        "dataset": {
            "num_selected": len(selected),
            "num_available": len(records),
            "unique_runs": len(set(run_ids)),
            "transition_ids": [
                str(sample.get("transition_id")) for sample in selected
            ],
        },
        "variants": variant_summary,
        "paired_deltas_true_minus_variant": paired_summary,
        "nested_ordering": nested_ordering,
        "schema_invalid_action_count": len(schema_invalid),
        "checks": checks,
        "reward_checks_passed": bool(reward_passed),
        "checkpoint_roles": role_result,
        "reasons": reasons,
        "passed": bool(passed),
        "outputs": {
            "records": str(records_path),
            "summary": str(output_dir / "reward_audit.json"),
            "csv": str(output_dir / "reward_audit.csv"),
        },
    }
    atomic_write_json(output_dir / "reward_audit.json", summary)
    with open(output_dir / "reward_audit.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "variant",
                "num_samples",
                "finite_rate",
                "mean",
                "std",
                "median",
                "min",
                "max",
                "paired_delta_mean",
                "paired_delta_ci_low",
                "paired_delta_ci_high",
                "win_rate",
            ]
        )
        for variant in variants:
            stats = variant_summary[variant]
            paired = paired_summary.get(variant, {})
            writer.writerow(
                [
                    variant,
                    stats["num_samples"],
                    stats["finite_rate"],
                    stats["mean"],
                    stats["std"],
                    stats["median"],
                    stats["min"],
                    stats["max"],
                    paired.get("mean"),
                    paired.get("ci_low"),
                    paired.get("ci_high"),
                    paired.get("win_rate"),
                ]
            )
    return summary


def audit_metrics(summary: Mapping[str, Any]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "reward_audit/passed": int(bool(summary.get("passed"))),
        "reward_audit/num_samples": summary.get("dataset", {}).get("num_selected", 0),
        "reward_audit/num_reasons": len(summary.get("reasons", [])),
    }
    for variant, stats in (summary.get("variants") or {}).items():
        for key in ("mean", "std", "finite_rate"):
            metrics[f"reward_audit/{variant}/{key}"] = stats.get(key)
    for variant, paired in (
        summary.get("paired_deltas_true_minus_variant") or {}
    ).items():
        for key in ("mean", "ci_low", "ci_high", "win_rate"):
            metrics[f"reward_audit/delta/{variant}/{key}"] = paired.get(key)
    for key, value in (summary.get("checks") or {}).items():
        metrics[f"reward_audit/check/{key}"] = int(bool(value))
    for key, value in (summary.get("nested_ordering") or {}).items():
        if isinstance(value, (int, float)):
            metrics[f"reward_audit/nested/{key}"] = value
    return metrics
