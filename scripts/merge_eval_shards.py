#!/usr/bin/env python3
"""Merge sample-disjoint evaluation shards into one evaluator artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

SUMMARY_KEYS = (
    "task",
    "mode",
    "requested_mode",
    "plan_mode",
    "model_path",
    "pam_model_path",
    "data_path",
    "generation_seeds",
    "generation_temperature",
    "top_p",
    "top_k",
    "lpips_available",
    "require_lpips",
    "motion_mask_config",
    "vq_vae_config_path",
    "vq_vae_checkpoint_path",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--protocol_output", type=Path, default=None)
    return parser.parse_args()


def _record_key(record: Dict[str, Any]) -> tuple:
    return (
        record.get("transition_id"),
        record.get("generation_seed"),
        record.get("torch_seed"),
        record.get("plan_mode"),
        record.get("plan_variant"),
        record.get("mode"),
        record.get("task"),
        record.get("model_path"),
        record.get("pam_model_path"),
    )


def _protocol_path(shard_path: Path) -> Path:
    return shard_path.with_name(shard_path.stem + ".protocol.json")


def merge_payloads(
    shard_paths: List[Path],
    *,
    data_path: str | None = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    if not shard_paths:
        raise ValueError("at least one shard input is required")
    protocols = []
    all_records: List[Dict[str, Any]] = []
    seen = set()
    for shard_path in shard_paths:
        payload = json.loads(shard_path.read_text(encoding="utf-8"))
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError(f"{shard_path} has no evaluation records")
        protocol_path = _protocol_path(shard_path)
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocols.append(protocol)
        for record in records:
            key = _record_key(record)
            if key in seen:
                raise ValueError(f"duplicate evaluation record across shards: {key}")
            seen.add(key)
            all_records.append(record)
    base_protocol = dict(protocols[0])
    for field in SUMMARY_KEYS:
        if field == "data_path":
            continue
        values = {json.dumps(p.get(field), sort_keys=True) for p in protocols}
        if len(values) != 1:
            raise ValueError(f"shard protocols disagree on {field}: {values}")
    resolved_data_path = (
        data_path
        if data_path is not None
        else base_protocol.get("data_path")
    )
    protocol = dict(base_protocol)
    protocol["data_path"] = resolved_data_path

    summary: Dict[str, Any] = {
        key: protocol.get(key)
        for key in SUMMARY_KEYS
    }
    summary["num_samples"] = len(all_records)
    generated_plans = [
        str(record["generated_plan"])
        for record in all_records
        if "generated_plan" in record
    ]
    if generated_plans:
        summary["generated_plan_unique_count"] = len(set(generated_plans))
        summary["generation_diversity_ratio"] = (
            len(set(generated_plans)) / len(generated_plans)
        )
    all_keys: List[str] = []
    for record in all_records:
        for key in record:
            if key not in all_keys:
                all_keys.append(key)
    for key in all_keys:
        vals = [
            record[key]
            for record in all_records
            if record.get(key) is not None
        ]
        if vals and all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in vals
        ):
            summary[f"mean_{key}"] = mean(vals)
    return summary, {"protocol": protocol, "records": all_records}


def main() -> None:
    args = parse_args()
    summary, merged = merge_payloads(
        args.inputs,
        data_path=args.data_path,
    )
    protocol_path = args.protocol_output or args.output.with_name(
        args.output.stem + ".protocol.json"
    )
    summary["protocol_path"] = str(protocol_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(
        json.dumps(merged["protocol"], indent=2) + "\n",
        encoding="utf-8",
    )
    args.output.write_text(
        json.dumps(
            {"summary": summary, "records": merged["records"]},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
