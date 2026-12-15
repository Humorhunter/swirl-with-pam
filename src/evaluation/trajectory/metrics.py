from __future__ import annotations

from typing import Iterable, Sequence


def token_metrics(predicted: Sequence[int], target: Sequence[int]):
    predicted = list(predicted)
    target = list(target)
    denom = max(len(predicted), len(target), 1)
    matches = sum(a == b for a, b in zip(predicted, target))
    return {
        "token_accuracy": matches / denom,
        "exact_match": float(predicted == target),
        "predicted_len": len(predicted),
        "target_len": len(target),
    }


def image_metrics(predicted: Sequence[int], target: Sequence[int]):
    predicted = list(predicted)
    target = list(target)
    n = min(len(predicted), len(target))
    matches = sum(predicted[i] == target[i] for i in range(n))
    mse = (
        sum((predicted[i] - target[i]) ** 2 for i in range(n)) / n
        if n
        else None
    )
    return {
        "image_token_accuracy": matches / max(len(target), 1),
        "image_token_mse": mse,
        "predicted_len": len(predicted),
        "target_len": len(target),
    }


def strip_special(ids: Iterable[int], special_ids: Iterable[int]) -> list[int]:
    special = set(special_ids)
    return [int(x) for x in ids if int(x) not in special]
