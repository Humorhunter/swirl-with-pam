#!/usr/bin/env python3
"""Aggregate per-seed G2 reward audits into the pre-registered gate decision."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(path))

from experiment_pipeline.common import atomic_write_json, utc_now


def _seed_from_audit(summary: Dict[str, Any]) -> int:
    path = str(summary.get("checkpoint_roles", {}).get("reward_model_path", ""))
    match = re.search(r"_s(\d+)(?:/|$)", path)
    if not match:
        raise ValueError(f"cannot infer training seed from reward path: {path!r}")
    return int(match.group(1))


def summarize_gate(manifest: Dict[str, Any], audit_paths: List[Path]) -> Dict[str, Any]:
    if manifest.get("kind") != "g2_recovery_protocol":
        raise ValueError("not a G2 recovery protocol manifest")
    seeds = [int(x) for x in manifest.get("intervention", {}).get("seeds", [42, 43, 44])]
    per_seed: List[Dict[str, Any]] = []
    seen_seeds = set()
    for path in audit_paths:
        summary = json.loads(path.read_text())
        training_seed = _seed_from_audit(summary)
        if training_seed in seen_seeds:
            raise ValueError(f"duplicate audit for training seed {training_seed}")
        seen_seeds.add(training_seed)
        checks = {str(k): bool(v) for k, v in summary.get("checks", {}).items()}
        nested_checks = {
            key: value
            for key, value in checks.items()
            if key.startswith("nested_") or key == "monotonic_perturb_1_gt_perturb_2"
        }
        common_checks = {
            key: value for key, value in checks.items() if key not in nested_checks
        }
        common_passed = all(common_checks.values()) and bool(
            summary.get("checkpoint_roles", {}).get("passed", True)
        )
        nested_passed = bool(nested_checks) and all(nested_checks.values())
        per_seed.append(
            {
                "training_seed": training_seed,
                "audit_path": str(path),
                "protocol_version": summary.get("config", {}).get("protocol_version"),
                "criterion_mode": summary.get("config", {}).get("criterion_mode"),
                "summary_passed": bool(summary.get("passed")),
                "common_passed": bool(common_passed),
                "nested_passed": bool(nested_passed),
                "common_checks": common_checks,
                "nested_checks": nested_checks,
                "nested_ordering": summary.get("nested_ordering"),
                "reasons": summary.get("reasons", []),
            }
        )
    per_seed.sort(key=lambda item: item["training_seed"])
    if sorted(seen_seeds) != sorted(seeds):
        raise ValueError(
            f"audit seeds {sorted(seen_seeds)} do not match manifest seeds {sorted(seeds)}"
        )
    protocol_version = manifest.get("protocol_version")
    criterion_mode = manifest.get("criterion_mode", "strict")
    min_passing = int(
        manifest.get("min_passing_seeds", 2 if criterion_mode == "proportional" else 3)
    )
    for item in per_seed:
        if item["criterion_mode"] != criterion_mode:
            raise ValueError("audit criterion_mode does not match manifest")
        if item["protocol_version"] != protocol_version:
            raise ValueError("audit protocol_version does not match manifest")
    common_all = all(item["common_passed"] for item in per_seed)
    passing_seeds = [
        item["training_seed"]
        for item in per_seed
        if item["common_passed"] and item["nested_passed"]
    ]
    failed_common = [
        item["training_seed"] for item in per_seed if not item["common_passed"]
    ]
    reasons: List[str] = []
    if not common_all:
        reasons.append(f"common checks failed for seeds: {failed_common}")
    if len(passing_seeds) < min_passing:
        reasons.append(
            f"only {len(passing_seeds)} seed(s) passed nested checks; need {min_passing}"
        )
    passed = bool(common_all and len(passing_seeds) >= min_passing)
    manifest_digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "kind": "g2_recovery_gate_summary",
        "created_at": utc_now(),
        "protocol_version": protocol_version,
        "protocol_manifest_sha256": manifest_digest,
        "criterion_mode": criterion_mode,
        "nested_win_rate_threshold": manifest.get("nested_win_rate_threshold"),
        "nested_chain_win_rate_threshold": manifest.get(
            "nested_chain_win_rate_threshold"
        ),
        "min_passing_seeds": min_passing,
        "seeds": per_seed,
        "common_checks_all_seeds_passed": bool(common_all),
        "passing_seed_count": len(passing_seeds),
        "passing_seeds": passing_seeds,
        "failed_common_seeds": failed_common,
        "reasons": reasons,
        "passed": bool(passed),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize_gate(
        json.loads(args.manifest.read_text()), list(args.audit)
    )
    atomic_write_json(args.output, summary)
    print(
        json.dumps(
            {
                "passed": summary["passed"],
                "protocol_version": summary["protocol_version"],
                "passing_seed_count": summary["passing_seed_count"],
                "passing_seeds": summary["passing_seeds"],
                "common_checks_all_seeds_passed": summary[
                    "common_checks_all_seeds_passed"
                ],
                "reasons": summary["reasons"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
