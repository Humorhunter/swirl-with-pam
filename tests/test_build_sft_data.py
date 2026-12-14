from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "scripts" / "build_sft_data.py"
    spec = importlib.util.spec_from_file_location("build_sft_data_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_fdm_uses_future_image_targets_not_actions():
    module = load_module()
    sample = {
        "fdp_prompt_ids": [1, 2, 3],
        "action_ids": [90, 91],
        "future_image_ids": [260000, 260001, 260002],
        "transition_id": "run0__s0",
        "run_id": "run0",
    }

    out = module.convert_sample(sample, "fdm", tokenizer=None, eos_id=2)

    assert out is not None
    assert out["input_ids"] == [1, 2, 3, 260000, 260001, 260002, 2]
    assert out["labels"] == [-100, -100, -100, 260000, 260001, 260002, 2]
    assert 90 not in out["labels"]
    assert out["task"] == "fdm"


def test_fdm_without_image_targets_is_skipped():
    module = load_module()
    sample = {"fdp_prompt_ids": [1, 2], "action_ids": [90, 91]}

    assert module.convert_sample(sample, "fdm", tokenizer=None, eos_id=2) is None


def test_idm_uses_future_actions_and_not_action_ids_fallback_wrongly():
    module = load_module()
    sample = {
        "idp_prompt_ids": [1, 2],
        "future_action_ids": [90, 91],
        "action_ids": [999],
        "transition_id": "run0__s1",
    }

    out = module.convert_sample(sample, "idm", tokenizer=None, eos_id=2)

    assert out is not None
    assert out["input_ids"] == [1, 2, 90, 91, 2]
    assert out["labels"] == [-100, -100, 90, 91, 2]


def test_pam_falls_back_to_action_ids_for_legacy_data():
    module = load_module()
    sample = {"pam_prompt_ids": [1], "action_ids": [90, 91]}

    out = module.convert_sample(sample, "pam", tokenizer=None, eos_id=2)

    assert out is not None
    assert out["labels"] == [-100, 90, 91, 2]


def test_does_not_duplicate_eos():
    module = load_module()
    sample = {"pam_prompt_ids": [1], "future_action_ids": [90, 2]}

    out = module.convert_sample(sample, "pam", tokenizer=None, eos_id=2)

    assert out is not None
    assert out["input_ids"] == [1, 90, 2]
    assert out["labels"] == [-100, 90, 2]
