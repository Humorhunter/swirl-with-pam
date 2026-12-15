from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.split_guard import assert_not_test_split_path


@pytest.mark.parametrize(
    "path",
    [
        "tokenized/trajectory_fdm/train/hf_dataset",
        "tokenized/trajectory_fdm/val/hf_dataset",
        "tokenized/trajectory_sft/train/hf_dataset",
    ],
)
def test_train_and_val_paths_are_allowed(path):
    assert_not_test_split_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "tokenized/trajectory_idm/id_test/hf_dataset",
        "tokenized/trajectory_pam/ood_test/hf_dataset",
    ],
)
def test_test_split_paths_are_rejected(path):
    with pytest.raises(ValueError, match="test split"):
        assert_not_test_split_path(path)
