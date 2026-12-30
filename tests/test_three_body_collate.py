from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo.three_body_train import collate_fn


class DummyTokenizer:
    pad_token_id = 0


def test_fdm_collate_has_prompt_and_actions_only():
    examples = [
        {"fdp_prompt_ids": [1, 2, 3], "future_action_ids": [9, 10]},
        {"fdp_prompt_ids": [4, 5], "future_action_ids": [11]},
    ]

    batch = collate_fn(examples, DummyTokenizer(), "fdm")

    assert batch["input_ids"].tolist() == [[1, 2, 3], [0, 4, 5]]
    assert "source_image_ids" not in batch
    assert len(batch["action_input_ids"]) == 2


def test_idm_collate_requires_and_returns_image_pairs():
    examples = [
        {
            "idp_prompt_ids": [1, 2],
            "future_action_ids": [9, 10],
            "source_image_ids": [100, 101],
            "target_image_ids": [102, 103],
            "frame_image_ids": [[100, 101], [102, 103], [104, 105]],
            "future_action_segments": [[9], [10]],
            "num_future_frames": 2,
        }
    ]

    batch = collate_fn(examples, DummyTokenizer(), "idm")

    assert [x.tolist() for x in batch["future_action_ids"]] == [[9, 10]]
    assert batch["source_image_ids"][0].tolist() == [100, 101]
    assert batch["target_image_ids"][0].tolist() == [102, 103]
    assert batch["frame_image_ids"][0].tolist() == [[100, 101], [102, 103], [104, 105]]
    assert batch["num_future_frames"] == [2]
    assert [x.tolist() for x in batch["future_action_segments"][0]] == [[9], [10]]


def test_pam_collate_uses_pam_prompt_and_legacy_action_field_is_not_required():
    examples = [
        {
            "pam_prompt_ids": [1],
            "reward_prompt_ids": [1, 2, 3],
            "future_action_ids": [9, 10],
            "source_image_ids": [100],
            "target_image_ids": [101],
            "frame_image_ids": [[100], [102], [104]],
            "future_image_ids": [104],
            "num_past_frames": 2,
            "num_future_frames": 1,
            "past_actions": ["a0"],
        }
    ]

    batch = collate_fn(examples, DummyTokenizer(), "pam")

    assert batch["input_ids"].tolist() == [[1]]
    assert batch["action_input_ids"][0].tolist() == [9, 10]
    assert batch["reward_prompt_ids"].tolist() == [[1, 2, 3]]
    assert batch["frame_image_ids"][0].tolist() == [[100], [102], [104]]
    assert batch["future_image_ids"][0].tolist() == [104]
    assert batch["num_past_frames"] == [2]
    assert batch["past_actions"] == [["a0"]]
