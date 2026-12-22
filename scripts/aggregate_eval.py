#!/usr/bin/env python3
"""Aggregate trajectory evaluation JSON files into CSV and cluster-bootstrap JSON."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiment_pipeline.common import atomic_write_json
from experiment_pipeline.metrics import cluster_bootstrap_ci, numeric_record_metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--bootstrap_seed", type=int, default=42)
    return parser.parse_args()


def infer_seed(path: Path, summary: Dict[str, Any]):
    if "seed" in summary:
        return summary["seed"]
    match = re.search(r"seed[_-]?(\d+)", path.name)
    return int(match.group(1)) if match else ""


def flatten(path: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    summary = payload.get("summary", payload)
    row = dict(summary)
    row["source"] = str(path)
    row["seed"] = infer_seed(path, summary)
    return row


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _clusters(records: Sequence[Mapping[str, Any]], source: str) -> List[str]:
    labels = []
    for index, record in enumerate(records):
        cluster = (
            record.get("transition_id")
            or record.get("run_id")
            or f"{source}:{index}"
        )
        labels.append(str(cluster))
    return labels


def _file_bootstrap_columns(
    row: Dict[str, Any],
    payload: Mapping[str, Any],
    path: Path,
    *,
    samples: int,
    seed: int,
) -> None:
    records = payload.get("records") or []
    if not records:
        return
    clusters = _clusters(records, str(path))
    for key in list(row):
        if not key.startswith("mean_"):
            continue
        metric = key[len("mean_") :]
        values = []
        metric_clusters = []
        for record, cluster in zip(records, clusters):
            value = record.get(metric)
            if _finite(value):
                values.append(float(value))
                metric_clusters.append(cluster)
        if not values:
            continue
        ci = cluster_bootstrap_ci(
            values,
            metric_clusters,
            samples=samples,
            seed=seed,
        )
        row[f"ci_low_{metric}"] = ci["ci_low"]
        row[f"ci_high_{metric}"] = ci["ci_high"]
        row[f"num_clusters_{metric}"] = ci["num_clusters"]


def aggregate_groups(
    payloads: Sequence[Mapping[str, Any]],
    paths: Sequence[Path],
    *,
    samples: int = 1000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    grouped_values: Dict[tuple, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    grouped_clusters: Dict[tuple, Dict[str, List[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    grouped_sources: Dict[tuple, List[str]] = defaultdict(list)
    for path, payload in zip(paths, payloads):
        summary = payload.get("summary", payload)
        group_key = (
            str(summary.get("task", "")),
            str(summary.get("mode", "")),
            str(summary.get("data_path", "")),
        )
        grouped_sources[group_key].append(str(path))
        records = payload.get("records") or []
        clusters = _clusters(records, str(path))
        for record, cluster in zip(records, clusters):
            for metric, values in numeric_record_metrics([record]).items():
                grouped_values[group_key][metric].extend(values)
                grouped_clusters[group_key][metric].extend([cluster] * len(values))

    groups: List[Dict[str, Any]] = []
    for group_key in sorted(grouped_values):
        task, mode, data_path = group_key
        metrics_payload: Dict[str, Any] = {}
        for metric in sorted(grouped_values[group_key]):
            values = grouped_values[group_key][metric]
            ci = cluster_bootstrap_ci(
                values,
                grouped_clusters[group_key][metric],
                samples=samples,
                seed=seed,
            )
            metrics_payload[metric] = ci
        groups.append(
            {
                "task": task,
                "mode": mode,
                "data_path": data_path,
                "sources": grouped_sources[group_key],
                "num_eval_files": len(grouped_sources[group_key]),
                "metrics": metrics_payload,
            }
        )
    return groups


def main():
    args = parse_args()
    payloads = []
    rows: List[Dict[str, Any]] = []
    keys: List[str] = []
    for path in args.inputs:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        payloads.append(payload)
        row = flatten(path, payload)
        _file_bootstrap_columns(
            row,
            payload,
            path,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        rows.append(row)
        for key in row:
            if key not in keys:
                keys.append(key)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    groups = aggregate_groups(
        payloads,
        args.inputs,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
    )
    aggregate_payload = {
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "rows": rows,
        "groups": groups,
    }
    output_json = args.output_json
    if output_json is None:
        output_json = args.output.with_suffix(".json")
    atomic_write_json(output_json, aggregate_payload)
    print(f"Wrote {len(rows)} rows -> {args.output}")
    print(f"Wrote aggregate JSON -> {output_json}")


if __name__ == "__main__":
    main()
