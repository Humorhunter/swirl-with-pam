from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.trajectory.metrics import image_metrics, strip_special, token_metrics


def test_token_metrics_counts_length_mismatch():
    result = token_metrics([1, 2], [1, 2, 3])
    assert result["token_accuracy"] == 2 / 3
    assert result["exact_match"] == 0.0


def test_image_metrics_and_special_stripping():
    result = image_metrics([10, 11, 12], [10, 13])
    assert result["image_token_accuracy"] == 0.5
    assert result["image_token_mse"] == 2.0
    assert strip_special([10, 2, 11, 3], [2, 3]) == [10, 11]
