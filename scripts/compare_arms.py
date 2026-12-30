#!/usr/bin/env python3
"""Compute paired arm contrasts and pre-registered H1-H4 gate reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiment_pipeline.common import atomic_write_json
from experiment_pipeline.metrics import percentile

FROZEN_BLANK_THRESHOLD = 0.005


@dataclass
class ArmFile:
    name: str
    seed: Optional[str]
    path: Path
    summary: Dict[str, Any]
    records: List[Dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="NAME[@SEED]=PATH",
        help="Evaluation JSON input; repeat for every arm/seed file.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--expected_split", default="val")
    parser.add_argument("--require_training_seeds", default="42,43,44")
    parser.add_argument("--h1_arm", default="pam_full")
    parser.add_argument("--h2_candidate", default="full")
    parser.add_argument("--h2_control", default="no_pam_reward")
    parser.add_argument("--h3_candidate", default="full_fdm_pam")
    parser.add_argument("--h3_control_copy", default="full_fdm_copy")
    parser.add_argument("--h3_control_no_pam", default="no_pam_reward_fdm_pam")
    parser.add_argument("--h3_support", default="two_body_fdm_copy")
    parser.add_argument("--h4_candidate", default=None)
    parser.add_argument("--h4_control", default=None)
    parser.add_argument("--h4_locked_test", action="store_true")
    parser.add_argument("--freeze_id", default="")
    parser.add_argument("--physical_labels_verified", action="store_true")
    parser.add_argument(
        "--allow_failure",
        action="store_true",
        help="Write gate reports and exit 0 even when claim_eligible is false",
    )
    return parser.parse_args()


def parse_csv_seeds(value: str) -> List[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def parse_arm_specs(specs: Sequence[str]) -> Dict[str, Dict[Optional[str], ArmFile]]:
    arms: Dict[str, Dict[Optional[str], ArmFile]] = defaultdict(dict)
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"arm spec must be NAME[@SEED]=PATH: {spec!r}")
        label, raw_path = spec.split("=", 1)
        label = label.strip()
        raw_path = raw_path.strip()
        if not label or not raw_path:
            raise ValueError(f"invalid arm spec: {spec!r}")
        if "@" in label:
            name, seed = label.rsplit("@", 1)
            seed = seed.strip() or None
        else:
            name, seed = label, None
        path = Path(raw_path)
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        summary = dict(payload.get("summary", {}))
        records = [dict(record) for record in payload.get("records", [])]
        if seed in arms[name]:
            existing = arms[name][seed]
            existing_splits = {str(record.get("split")) for record in existing.records}
            incoming_splits = {str(record.get("split")) for record in records}
            overlap = existing_splits & incoming_splits
            if overlap:
                raise ValueError(
                    f"duplicate arm/seed/split input: {name}@{seed} splits {sorted(overlap)}"
                )
            existing.records.extend(records)
            for key in ("lpips_available", "require_lpips"):
                if key in summary:
                    existing.summary[key] = (
                        bool(existing.summary.get(key, True))
                        and bool(summary[key])
                    )
            continue
        arms[name][seed] = ArmFile(
            name=name,
            seed=seed,
            path=path,
            summary=summary,
            records=records,
        )
    return dict(arms)


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def trajectory_key(record: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    run_id = record.get("run_id")
    window_start = record.get("window_start")
    if run_id is None or window_start is None:
        return None
    return (str(run_id), str(window_start))


def trajectory_table(
    records: Sequence[Mapping[str, Any]],
    metric: str,
    expected_splits: Set[str],
) -> Dict[str, Any]:
    grouped: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    runs: Dict[Tuple[str, str], str] = {}
    split_mismatches: List[Dict[str, Any]] = []
    missing_identity = 0
    missing_metric = 0
    used_records = 0
    for record in records:
        split = str(record.get("split", ""))
        if split not in expected_splits:
            split_mismatches.append(
                {
                    "run_id": record.get("run_id"),
                    "window_start": record.get("window_start"),
                    "split": split,
                }
            )
            continue
        key = trajectory_key(record)
        if key is None:
            missing_identity += 1
            continue
        value = record.get(metric)
        if not _finite(value):
            missing_metric += 1
            continue
        grouped[key].append(float(value))
        runs[key] = key[0]
        used_records += 1
    values = {key: sum(items) / len(items) for key, items in grouped.items()}
    return {
        "values": values,
        "runs": {key: runs[key] for key in values},
        "split_mismatches": split_mismatches,
        "missing_identity_records": missing_identity,
        "missing_metric_records": missing_metric,
        "used_records": used_records,
        "total_records": len(records),
    }


def arm_seed_tables(
    arms: Mapping[str, Mapping[Optional[str], ArmFile]],
    arm_name: str,
    metric: str,
    seeds: Sequence[str],
    expected_splits: Set[str],
) -> Dict[str, Any]:
    files = arms.get(arm_name, {})
    missing_file_seeds = [seed for seed in seeds if seed not in files]
    per_seed: Dict[str, Dict[str, Any]] = {}
    coverage_issues: List[Dict[str, Any]] = []
    for seed in seeds:
        if seed not in files:
            continue
        table = trajectory_table(files[seed].records, metric, expected_splits)
        per_seed[seed] = table
        if table["split_mismatches"]:
            coverage_issues.append(
                {
                    "seed": seed,
                    "split_mismatches": len(table["split_mismatches"]),
                }
            )
    common_keys: Optional[Set[Tuple[str, str]]] = None
    for seed in seeds:
        if seed not in per_seed:
            common_keys = set()
            break
        keys = set(per_seed[seed]["values"])
        common_keys = keys if common_keys is None else common_keys & keys
    common_keys = common_keys or set()
    pooled_values: Dict[Tuple[str, str], float] = {}
    pooled_runs: Dict[Tuple[str, str], str] = {}
    for key in sorted(common_keys):
        pooled_values[key] = sum(
            per_seed[seed]["values"][key] for seed in seeds
        ) / len(seeds)
        pooled_runs[key] = per_seed[seeds[0]]["runs"][key]
    return {
        "arm": arm_name,
        "metric": metric,
        "seeds": list(seeds),
        "missing_file_seeds": missing_file_seeds,
        "per_seed": per_seed,
        "values": pooled_values,
        "runs": pooled_runs,
        "coverage_issues": coverage_issues,
    }


def bootstrap_stats(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    direction: str,
    null_value: float,
    samples: int,
    seed: int,
    alpha: float,
    candidate_values: Optional[Sequence[float]] = None,
    baseline_values: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    if len(values) != len(clusters):
        raise ValueError("values and clusters length mismatch")
    if not values:
        return {
            "n_pairs": 0,
            "num_clusters": 0,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": 1.0,
            "win_rate": None,
            "candidate_mean": None,
            "baseline_mean": None,
        }
    grouped: Dict[str, List[int]] = defaultdict(list)
    for index, cluster in enumerate(clusters):
        grouped[str(cluster)].append(index)
    keys = sorted(grouped)
    rng = random.Random(int(seed))
    means: List[float] = []
    for _ in range(max(1, int(samples))):
        sampled_indices: List[int] = []
        for _ in range(len(keys)):
            sampled_indices.extend(grouped[keys[rng.randrange(len(keys))]])
        means.append(
            sum(float(values[index]) for index in sampled_indices)
            / len(sampled_indices)
        )
    if direction == "lower":
        p_value = (sum(mean >= null_value for mean in means) + 1.0) / (
            len(means) + 1.0
        )
        wins = sum(float(value) < null_value for value in values)
    elif direction == "higher":
        p_value = (sum(mean <= null_value for mean in means) + 1.0) / (
            len(means) + 1.0
        )
        wins = sum(float(value) > null_value for value in values)
    else:
        raise ValueError(f"direction must be 'lower' or 'higher': {direction!r}")
    return {
        "n_pairs": len(values),
        "num_clusters": len(keys),
        "mean": sum(float(value) for value in values) / len(values),
        "ci_low": percentile(means, alpha / 2.0),
        "ci_high": percentile(means, 1.0 - alpha / 2.0),
        "p_value": float(p_value),
        "win_rate": float(wins / len(values)),
        "candidate_mean": (
            sum(float(value) for value in candidate_values) / len(candidate_values)
            if candidate_values
            else None
        ),
        "baseline_mean": (
            sum(float(value) for value in baseline_values) / len(baseline_values)
            if baseline_values
            else None
        ),
    }


def paired_contrast(
    arms: Mapping[str, Mapping[Optional[str], ArmFile]],
    candidate_name: str,
    baseline_name: str,
    metric: str,
    seeds: Sequence[str],
    expected_splits: Set[str],
    *,
    direction: str,
    samples: int,
    seed: int,
    alpha: float,
    null_value: float = 0.0,
) -> Dict[str, Any]:
    cand = arm_seed_tables(arms, candidate_name, metric, seeds, expected_splits)
    base = arm_seed_tables(arms, baseline_name, metric, seeds, expected_splits)
    identity_sets_match = True
    identity_mismatches: List[Dict[str, Any]] = []
    per_seed_deltas: Dict[str, Dict[str, Any]] = {}
    for seed_value in seeds:
        if seed_value not in cand["per_seed"] or seed_value not in base["per_seed"]:
            identity_sets_match = False
            identity_mismatches.append(
                {"seed": seed_value, "issue": "missing_seed_table"}
            )
            continue
        cand_keys = set(cand["per_seed"][seed_value]["values"])
        base_keys = set(base["per_seed"][seed_value]["values"])
        if cand_keys != base_keys:
            identity_sets_match = False
        deltas = []
        clusters = []
        for key in sorted(cand_keys & base_keys):
            c_run = cand["per_seed"][seed_value]["runs"][key]
            b_run = base["per_seed"][seed_value]["runs"][key]
            if c_run != b_run:
                identity_sets_match = False
                identity_mismatches.append(
                    {"seed": seed_value, "key": list(key), "issue": "run_mismatch"}
                )
                continue
            deltas.append(
                cand["per_seed"][seed_value]["values"][key]
                - base["per_seed"][seed_value]["values"][key]
            )
            clusters.append(c_run)
        per_seed_deltas[seed_value] = {
            "mean_delta": (
                sum(deltas) / len(deltas) if deltas else None
            ),
            "n_pairs": len(deltas),
            "direction_ok": (
                all(
                    delta < 0 if direction == "lower" else delta > 0
                    for delta in deltas
                )
                if deltas
                else False
            ),
            "mean_direction_ok": (
                (
                    sum(deltas) / len(deltas) < 0
                    if direction == "lower"
                    else sum(deltas) / len(deltas) > 0
                )
                if deltas
                else False
            ),
        }
    pooled_cand = cand["values"]
    pooled_base = base["values"]
    if set(pooled_cand) != set(pooled_base):
        identity_sets_match = False
    paired_keys = [
        key for key in sorted(set(pooled_cand) & set(pooled_base))
        if cand["runs"][key] == base["runs"][key]
    ]
    union_keys = set(pooled_cand) | set(pooled_base)
    candidate_values = [pooled_cand[key] for key in paired_keys]
    baseline_values = [pooled_base[key] for key in paired_keys]
    deltas = [c - b for c, b in zip(candidate_values, baseline_values)]
    clusters = [cand["runs"][key] for key in paired_keys]
    stats = bootstrap_stats(
        deltas,
        clusters,
        direction=direction,
        null_value=null_value,
        samples=samples,
        seed=seed,
        alpha=alpha,
        candidate_values=candidate_values,
        baseline_values=baseline_values,
    )
    stats["coverage"] = (
        len(paired_keys) / len(union_keys) if union_keys else None
    )
    stats["identity_union_size"] = len(union_keys)
    stats["identity_sets_match"] = bool(identity_sets_match)
    stats["identity_mismatches"] = identity_mismatches[:20]
    stats["missing_pair_identities"] = len(
        set(pooled_cand) ^ set(pooled_base)
    )
    stats["missing_file_seeds"] = {
        "candidate": cand["missing_file_seeds"],
        "baseline": base["missing_file_seeds"],
    }
    stats["split_mismatches"] = {
        "candidate": cand["coverage_issues"],
        "baseline": base["coverage_issues"],
    }
    stats["per_seed"] = per_seed_deltas
    stats["all_seed_directions_ok"] = bool(per_seed_deltas) and all(
        item["mean_direction_ok"] for item in per_seed_deltas.values()
    )
    stats["candidate"] = candidate_name
    stats["baseline"] = baseline_name
    stats["metric"] = metric
    stats["direction"] = direction
    return stats


def single_metric_stats(
    arms: Mapping[str, Mapping[Optional[str], ArmFile]],
    arm_name: str,
    metric: str,
    seeds: Sequence[str],
    expected_splits: Set[str],
    *,
    direction: str,
    null_value: float,
    samples: int,
    seed: int,
    alpha: float,
) -> Dict[str, Any]:
    tables = arm_seed_tables(arms, arm_name, metric, seeds, expected_splits)
    keys = sorted(tables["values"])
    values = [tables["values"][key] for key in keys]
    clusters = [tables["runs"][key] for key in keys]
    stats = bootstrap_stats(
        values,
        clusters,
        direction=direction,
        null_value=null_value,
        samples=samples,
        seed=seed,
        alpha=alpha,
    )
    stats["identity_sets_match"] = bool(keys) and not tables["missing_file_seeds"]
    stats["missing_file_seeds"] = tables["missing_file_seeds"]
    stats["split_mismatches"] = tables["coverage_issues"]
    stats["per_seed"] = {
        seed_value: {
            "mean": (
                sum(table["values"].values()) / len(table["values"])
                if table["values"]
                else None
            ),
            "n_pairs": len(table["values"]),
        }
        for seed_value, table in tables["per_seed"].items()
    }
    stats["arm"] = arm_name
    stats["metric"] = metric
    stats["direction"] = direction
    return stats


def holm_adjust(p_values: Mapping[str, float]) -> Dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: (float(item[1]), item[0]))
    count = len(ordered)
    adjusted: Dict[str, float] = {}
    running = 0.0
    for index, (name, raw_p) in enumerate(ordered):
        candidate = min(1.0, (count - index) * float(raw_p))
        running = max(running, candidate)
        adjusted[name] = float(running)
    return adjusted


def _gate_result(
    *,
    base_passed: bool,
    p_value: float,
    reasons: Sequence[str],
    checks: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "base_passed": bool(base_passed),
        "passed": bool(base_passed),
        "p_value": float(p_value) if _finite(p_value) else 1.0,
        "holm_p": None,
        "reasons": list(reasons),
        "checks": dict(checks),
        "evidence": dict(evidence),
    }


def _plan_record_check(arms, arm_name, seeds, expected_splits):
    files = arms.get(arm_name, {})
    invalid = 0
    checked = 0
    missing_fields = 0
    for seed_value in seeds:
        arm_file = files.get(seed_value)
        if arm_file is None:
            continue
        for record in arm_file.records:
            if str(record.get("split", "")) not in expected_splits:
                continue
            checked += 1
            if record.get("plan_true_empty") is None or record.get(
                "plan_ranking_no_plan_scored"
            ) is None:
                missing_fields += 1
                continue
            if float(record["plan_true_empty"]) != 0.0:
                invalid += 1
            if float(record["plan_ranking_no_plan_scored"]) != 0.0:
                invalid += 1
    return {
        "checked_records": checked,
        "empty_or_no_plan_failures": invalid,
        "missing_plan_fields": missing_fields,
        "passed": checked > 0 and invalid == 0 and missing_fields == 0,
    }


def evaluate_h1(arms, args, seeds, expected_splits) -> Dict[str, Any]:
    nll = single_metric_stats(
        arms,
        args.h1_arm,
        "nll_delta_true_minus_length_matched",
        seeds,
        expected_splits,
        direction="lower",
        null_value=0.0,
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    ranking = single_metric_stats(
        arms,
        args.h1_arm,
        "ranking_accuracy",
        seeds,
        expected_splits,
        direction="higher",
        null_value=0.5,
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    plan_check = _plan_record_check(
        arms, args.h1_arm, seeds, expected_splits
    )
    seed_direction_ok = bool(nll["per_seed"]) and all(
        item["mean"] is not None and item["mean"] < 0.0
        for item in nll["per_seed"].values()
    )
    checks = {
        "plan_inputs_valid": plan_check["passed"],
        "nll_ci_upper_below_zero": nll["ci_high"] is not None
        and nll["ci_high"] < 0.0,
        "ranking_accuracy_above_chance": ranking["mean"] is not None
        and ranking["mean"] > 0.5
        and ranking["ci_low"] is not None
        and ranking["ci_low"] > 0.5,
        "seed_direction_consistent": seed_direction_ok,
        "all_seeds_present": not nll["missing_file_seeds"]
        and not ranking["missing_file_seeds"],
    }
    reasons = [name for name, passed in checks.items() if not passed]
    if nll["n_pairs"] <= 0:
        reasons.append("no_paired_h1_trajectories")
    if ranking["n_pairs"] <= 0:
        reasons.append("no_h1_ranking_trajectories")
    return _gate_result(
        base_passed=all(checks.values()) and nll["n_pairs"] > 0,
        p_value=nll["p_value"],
        reasons=reasons,
        checks=checks,
        evidence={
            "nll_contrast": nll,
            "ranking_accuracy": ranking,
            "plan_input_check": plan_check,
        },
    )


def evaluate_h2(arms, args, seeds, expected_splits) -> Dict[str, Any]:
    nll = paired_contrast(
        arms,
        args.h2_candidate,
        args.h2_control,
        "teacher_nll",
        seeds,
        expected_splits,
        direction="lower",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    accuracy = paired_contrast(
        arms,
        args.h2_candidate,
        args.h2_control,
        "teacher_token_accuracy",
        seeds,
        expected_splits,
        direction="higher",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    diversity = paired_contrast(
        arms,
        args.h2_candidate,
        args.h2_control,
        "action_pairwise_normalized_edit_distance",
        seeds,
        expected_splits,
        direction="higher",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    empty = paired_contrast(
        arms,
        args.h2_candidate,
        args.h2_control,
        "empty_plan_rate",
        seeds,
        expected_splits,
        direction="lower",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    invalid = paired_contrast(
        arms,
        args.h2_candidate,
        args.h2_control,
        "action_invalid_format_rate",
        seeds,
        expected_splits,
        direction="lower",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    diversity_ratio = None
    if (
        diversity["baseline_mean"] is not None
        and diversity["candidate_mean"] is not None
    ):
        if diversity["baseline_mean"] > 0:
            diversity_ratio = (
                diversity["candidate_mean"] / diversity["baseline_mean"]
            )
        elif diversity["baseline_mean"] == 0:
            diversity_ratio = 1.0 if diversity["candidate_mean"] >= 0 else 0.0
    diversity_pass = (
        diversity["ci_low"] is not None
        and diversity["ci_low"] >= -0.20
        and diversity_ratio is not None
        and diversity_ratio >= 0.80
    )
    empty_pass = (
        empty["ci_high"] is not None and empty["ci_high"] <= 0.02
    )
    invalid_pass = (
        invalid["ci_high"] is not None and invalid["ci_high"] <= 0.02
    )
    identity_ok = all(
        item["identity_sets_match"]
        for item in (nll, accuracy, diversity, empty, invalid)
    )
    seed_direction_ok = all(
        item["all_seed_directions_ok"] for item in (nll, accuracy)
    )
    checks = {
        "paired_identity_sets_match": identity_ok,
        "teacher_nll_improves": nll["ci_high"] is not None
        and nll["ci_high"] < 0.0,
        "teacher_accuracy_improves": accuracy["ci_low"] is not None
        and accuracy["ci_low"] > 0.0,
        "seed_direction_consistent": seed_direction_ok,
        "diversity_retained": diversity_pass,
        "empty_rate_guardrail": empty_pass,
        "invalid_format_guardrail": invalid_pass,
        "all_seeds_present": not nll["missing_file_seeds"]["candidate"]
        and not nll["missing_file_seeds"]["baseline"],
    }
    reasons = [name for name, passed in checks.items() if not passed]
    if nll["n_pairs"] <= 0:
        reasons.append("no_paired_h2_trajectories")
    return _gate_result(
        base_passed=all(checks.values()) and nll["n_pairs"] > 0,
        p_value=max(nll["p_value"], accuracy["p_value"]),
        reasons=reasons,
        checks=checks,
        evidence={
            "teacher_nll": nll,
            "teacher_token_accuracy": accuracy,
            "diversity": diversity,
            "diversity_ratio": diversity_ratio,
            "diversity_margin": -0.20,
            "empty_plan_rate": empty,
            "invalid_format_rate": invalid,
        },
    )


H3_GUARDRAILS: Sequence[Tuple[str, str, float, str]] = (
    ("background_lpips", "upper", 0.02, "lower"),
    ("valid_image_rate", "lower", -0.01, "higher"),
    ("blank_corrupt_rate", "upper", 0.01, "lower"),
    ("source_copy_rate", "upper", 0.02, "lower"),
    ("motion_metric_coverage", "lower", -0.02, "higher"),
    ("collapse_screen_failure_rate", "upper", 0.02, "lower"),
)


def _lpips_protocol_present(
    arms: Mapping[str, Mapping[Optional[str], ArmFile]],
    names: Sequence[str],
    seeds: Sequence[str],
) -> bool:
    for name in names:
        files = arms.get(name, {})
        for seed_value in seeds:
            arm_file = files.get(seed_value)
            if arm_file is None:
                return False
            if arm_file.summary.get("lpips_available") is not True:
                return False
            if arm_file.summary.get("require_lpips") is not True:
                return False
    return True


def _h3_contrast(
    arms,
    candidate: str,
    baseline: str,
    seeds: Sequence[str],
    expected_splits: Set[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    primary = paired_contrast(
        arms,
        candidate,
        baseline,
        "motion_lpips",
        seeds,
        expected_splits,
        direction="lower",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    guardrails: Dict[str, Any] = {}
    guard_checks: Dict[str, bool] = {}
    for metric, bound_type, margin, direction in H3_GUARDRAILS:
        stats = paired_contrast(
            arms,
            candidate,
            baseline,
            metric,
            seeds,
            expected_splits,
            direction=direction,
            samples=args.bootstrap_samples,
            seed=args.seed,
            alpha=args.alpha,
        )
        if bound_type == "upper":
            passed = stats["ci_high"] is not None and stats["ci_high"] <= margin
        else:
            passed = stats["ci_low"] is not None and stats["ci_low"] >= margin
        guardrails[metric] = stats
        guard_checks[f"{metric}_{bound_type}_bound"] = bool(passed)
    checks = {
        "motion_lpips_ci_upper_below_zero": primary["ci_high"] is not None
        and primary["ci_high"] < 0.0,
        "paired_identity_sets_match": primary["identity_sets_match"],
        "all_seeds_present": not primary["missing_file_seeds"]["candidate"]
        and not primary["missing_file_seeds"]["baseline"],
        "lpips_available": _lpips_protocol_present(
            arms, (candidate, baseline), seeds
        ),
        "seed_direction_consistent": primary["all_seed_directions_ok"],
        **guard_checks,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    if primary["n_pairs"] <= 0:
        reasons.append("no_paired_h3_trajectories")
    base_passed = all(checks.values()) and primary["n_pairs"] > 0
    return {
        "candidate": candidate,
        "baseline": baseline,
        "base_passed": bool(base_passed),
        "p_value": primary["p_value"],
        "reasons": reasons,
        "checks": checks,
        "primary": primary,
        "guardrails": guardrails,
    }


def evaluate_h3(arms, args, seeds, expected_splits) -> Dict[str, Any]:
    copy_contrast = _h3_contrast(
        arms,
        args.h3_candidate,
        args.h3_control_copy,
        seeds,
        expected_splits,
        args,
    )
    no_pam_contrast = _h3_contrast(
        arms,
        args.h3_candidate,
        args.h3_control_no_pam,
        seeds,
        expected_splits,
        args,
    )
    support = paired_contrast(
        arms,
        args.h3_candidate,
        args.h3_support,
        "motion_lpips",
        seeds,
        expected_splits,
        direction="lower",
        samples=args.bootstrap_samples,
        seed=args.seed,
        alpha=args.alpha,
    )
    support_direction_ok = (
        support["mean"] is not None and support["mean"] < 0.0
    )
    checks = {
        "copy_contrast_passed": copy_contrast["base_passed"],
        "no_pam_contrast_passed": no_pam_contrast["base_passed"],
        "support_same_direction": support_direction_ok,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    for label, contrast in (
        ("copy", copy_contrast),
        ("no_pam", no_pam_contrast),
    ):
        reasons.extend(f"{label}:{reason}" for reason in contrast["reasons"])
    if not support_direction_ok:
        reasons.append("support_contrast_not_lower_motion_lpips")
    iut_p = max(copy_contrast["p_value"], no_pam_contrast["p_value"])
    return _gate_result(
        base_passed=all(checks.values()),
        p_value=iut_p,
        reasons=reasons,
        checks={
            **checks,
            "copy": copy_contrast["checks"],
            "no_pam": no_pam_contrast["checks"],
        },
        evidence={
            "copy_contrast": copy_contrast,
            "no_pam_contrast": no_pam_contrast,
            "support_contrast": support,
            "intersection_union": True,
        },
    )


def evaluate_h4(arms, args, seeds, h3_result, expected_splits) -> Dict[str, Any]:
    persistence_checks = {
        "copy_seed_directions": (
            h3_result["evidence"]["copy_contrast"]["primary"][
                "all_seed_directions_ok"
            ]
        )
        if h3_result["evidence"].get("copy_contrast")
        else False,
        "no_pam_seed_directions": (
            h3_result["evidence"]["no_pam_contrast"]["primary"][
                "all_seed_directions_ok"
            ]
        )
        if h3_result["evidence"].get("no_pam_contrast")
        else False,
    }
    checks: Dict[str, bool] = {
        "persistence_seed_directions": all(persistence_checks.values()),
        "locked_test_declared": bool(args.h4_locked_test),
        "freeze_id_declared": bool(str(args.freeze_id).strip()),
        "physical_labels_verified": bool(args.physical_labels_verified),
        "locked_test_arm_names": bool(args.h4_candidate and args.h4_control),
    }
    reasons = [name for name, passed in checks.items() if not passed]
    test_contrast: Dict[str, Any] = {"n_pairs": 0, "p_value": 1.0}
    if args.h4_candidate and args.h4_control:
        test_contrast = paired_contrast(
            arms,
            args.h4_candidate,
            args.h4_control,
            "motion_lpips",
            seeds,
            {"id_test", "ood_test"},
            direction="lower",
            samples=args.bootstrap_samples,
            seed=args.seed,
            alpha=args.alpha,
        )
        checks["locked_test_ci_upper_below_zero"] = (
            test_contrast["ci_high"] is not None
            and test_contrast["ci_high"] < 0.0
        )
        checks["locked_test_identity_sets_match"] = test_contrast[
            "identity_sets_match"
        ]
        checks["locked_test_all_seeds_present"] = not test_contrast[
            "missing_file_seeds"
        ]["candidate"] and not test_contrast["missing_file_seeds"]["baseline"]
        if test_contrast["n_pairs"] <= 0:
            reasons.append("no_paired_h4_locked_test_trajectories")
        reasons.extend(
            name
            for name in (
                "locked_test_ci_upper_below_zero",
                "locked_test_identity_sets_match",
                "locked_test_all_seeds_present",
            )
            if not checks[name]
        )
    checks["physical_validity"] = bool(args.physical_labels_verified)
    base_passed = all(checks.values()) and test_contrast["n_pairs"] > 0
    if not args.physical_labels_verified:
        reasons.append("physical_labels_blocked_no_verified_physical_state_labels")
    return _gate_result(
        base_passed=base_passed,
        p_value=test_contrast.get("p_value", 1.0),
        reasons=reasons,
        checks=checks,
        evidence={
            "persistence": persistence_checks,
            "locked_test_contrast": test_contrast,
            "freeze_id": str(args.freeze_id),
            "physical_labels_verified": bool(args.physical_labels_verified),
            "physical_state_metrics": None,
        },
    )


def _format_num(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.6g}"
    return str(value)


def write_reports(output_dir: Path, report: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "gate_report.json", report)
    csv_path = output_dir / "gate_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "gate",
                "passed",
                "base_passed",
                "p_value",
                "holm_p",
                "reasons",
            ],
        )
        writer.writeheader()
        for gate_name in ("H1", "H2", "H3", "H4"):
            gate = report["gates"][gate_name]
            writer.writerow(
                {
                    "gate": gate_name,
                    "passed": gate["passed"],
                    "base_passed": gate["base_passed"],
                    "p_value": _format_num(gate["p_value"]),
                    "holm_p": _format_num(gate.get("holm_p")),
                    "reasons": "; ".join(gate.get("reasons", [])),
                }
            )
    lines = [
        "# Paired Arm Gate Report",
        "",
        f"- Bootstrap samples: {report['bootstrap_samples']}",
        f"- Bootstrap seed: {report['bootstrap_seed']}",
        f"- Expected validation split: {report['expected_split']}",
        f"- Training seeds: {', '.join(report['training_seeds'])}",
        f"- Claim eligible: `{str(report['claim_eligible']).lower()}`",
        "",
        "| Gate | Passed | Base passed | p | Holm p | Reasons |",
        "|---|---|---|---|---|---|",
    ]
    for gate_name in ("H1", "H2", "H3", "H4"):
        gate = report["gates"][gate_name]
        lines.append(
            "| {gate} | {passed} | {base_passed} | {p} | {holm_p} | {reasons} |".format(
                gate=gate_name,
                passed=_format_num(gate["passed"]),
                base_passed=_format_num(gate["base_passed"]),
                p=_format_num(gate.get("p_value")),
                holm_p=_format_num(gate.get("holm_p")),
                reasons="; ".join(gate.get("reasons", [])),
            )
        )
    (output_dir / "gate_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    arms = parse_arm_specs(args.arm)
    seeds = parse_csv_seeds(args.require_training_seeds)
    expected_splits = {str(args.expected_split)}
    h1 = evaluate_h1(arms, args, seeds, expected_splits)
    h2 = evaluate_h2(arms, args, seeds, expected_splits)
    h3 = evaluate_h3(arms, args, seeds, expected_splits)
    h4 = evaluate_h4(arms, args, seeds, h3, expected_splits)
    gates = {"H1": h1, "H2": h2, "H3": h3, "H4": h4}
    holm = holm_adjust(
        {name: gate["p_value"] for name, gate in gates.items()}
    )
    for name, gate in gates.items():
        gate["holm_p"] = holm[name]
        gate["passed"] = bool(
            gate["base_passed"] and holm[name] < float(args.alpha)
        )
        if gate["base_passed"] and not gate["passed"]:
            gate["reasons"].append("holm_adjusted_p_not_below_alpha")
    claim_eligible = all(gate["passed"] for gate in gates.values())
    arm_inventory = {
        name: {
            str(seed_value): str(arm_file.path)
            for seed_value, arm_file in sorted(
                files.items(), key=lambda item: str(item[0])
            )
        }
        for name, files in sorted(arms.items())
    }
    return {
        "bootstrap_samples": int(args.bootstrap_samples),
        "bootstrap_seed": int(args.seed),
        "alpha": float(args.alpha),
        "expected_split": str(args.expected_split),
        "training_seeds": seeds,
        "arms": arm_inventory,
        "gates": gates,
        "holm": holm,
        "claim_eligible": bool(claim_eligible),
        "physical_labels_verified": bool(args.physical_labels_verified),
        "locked_test": bool(args.h4_locked_test),
        "freeze_id": str(args.freeze_id),
    }


def main() -> int:
    args = parse_args()
    if args.bootstrap_samples < 1:
        raise ValueError("bootstrap samples must be positive")
    if not (0.0 < args.alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")
    report = build_report(args)
    write_reports(args.output_dir, report)
    print(
        json.dumps(
            {
                "claim_eligible": report["claim_eligible"],
                "gates": {
                    name: {
                        "passed": gate["passed"],
                        "base_passed": gate["base_passed"],
                        "p_value": gate["p_value"],
                        "holm_p": gate["holm_p"],
                        "reasons": gate["reasons"],
                    }
                    for name, gate in report["gates"].items()
                },
                "output": str(args.output_dir / "gate_report.json"),
            },
            indent=2,
        )
    )
    return 0 if report["claim_eligible"] or args.allow_failure else 1


if __name__ == "__main__":
    raise SystemExit(main())
