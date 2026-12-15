"""Guards that keep held-out test splits out of training loaders."""

from __future__ import annotations

from pathlib import Path

TEST_SPLIT_MARKERS = ("id_test", "ood_test")


def assert_not_test_split_path(path: str | Path) -> None:
    """Raise if a dataset path clearly points at a held-out test split."""
    parts = {part.lower() for part in Path(str(path)).parts}
    found = sorted(parts & set(TEST_SPLIT_MARKERS))
    if found:
        raise ValueError(
            f"refusing to load test split {found} into training: {path}"
        )
