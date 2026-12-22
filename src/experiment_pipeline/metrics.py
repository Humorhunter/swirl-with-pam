"""Statistical aggregation helpers for experiment metrics."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Optional[Sequence[str]] = None,
    *,
    samples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    items = [float(value) for value in values]
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "num_clusters": 0,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
        }
    if clusters is None:
        cluster_labels = [str(index) for index in range(n)]
    else:
        if len(clusters) != n:
            raise ValueError("clusters length must match values length")
        cluster_labels = [str(label) for label in clusters]
    grouped: Dict[str, List[float]] = defaultdict(list)
    for label, value in zip(cluster_labels, items):
        grouped[label].append(value)
    keys = sorted(grouped)
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(max(1, int(samples))):
        sampled_values: List[float] = []
        for _ in range(len(keys)):
            key = keys[rng.randrange(len(keys))]
            sampled_values.extend(grouped[key])
        boot_means.append(sum(sampled_values) / len(sampled_values))
    return {
        "n": n,
        "num_clusters": len(keys),
        "mean": sum(items) / n,
        "ci_low": percentile(boot_means, alpha / 2.0),
        "ci_high": percentile(boot_means, 1.0 - alpha / 2.0),
        "bootstrap_samples": int(samples),
        "bootstrap_seed": int(seed),
    }


def paired_delta_summary(
    candidate: Sequence[float],
    baseline: Sequence[float],
    clusters: Optional[Sequence[str]] = None,
    *,
    samples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    if len(candidate) != len(baseline):
        raise ValueError("paired sequences must have the same length")
    deltas = [float(a) - float(b) for a, b in zip(candidate, baseline)]
    summary = cluster_bootstrap_ci(
        deltas, clusters, samples=samples, seed=seed
    )
    summary.update(
        {
            "candidate_mean": sum(float(x) for x in candidate) / len(candidate)
            if candidate
            else None,
            "baseline_mean": sum(float(x) for x in baseline) / len(baseline)
            if baseline
            else None,
            "win_rate": (
                sum(1 for delta in deltas if delta > 0) / len(deltas)
                if deltas
                else None
            ),
            "tie_rate": (
                sum(1 for delta in deltas if delta == 0) / len(deltas)
                if deltas
                else None
            ),
        }
    )
    return summary


def numeric_record_metrics(records: Iterable[Mapping[str, Any]]) -> Dict[str, List[float]]:
    by_key: Dict[str, List[float]] = defaultdict(list)
    for record in records:
        for key, value in record.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                by_key[key].append(float(value))
    return dict(by_key)
