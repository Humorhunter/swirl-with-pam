from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def load_pam_module():
    path = Path(__file__).resolve().parents[1] / "src" / "grpo_pam" / "train_grpo.py"
    spec = importlib.util.spec_from_file_location("grpo_pam_train_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    original_save = torch.save
    try:
        spec.loader.exec_module(module)
    finally:
        torch.save = original_save
    return module


class DummyTokenizer:
    pad_token_id = 0


def test_collate_pam_left_pads_prompts_and_preserves_metadata():
    module = load_pam_module()
    examples = [
        {
            "pam_prompt_ids": [11, 12],
            "reward_prompt_ids": [21],
            "source_image_ids": [1, 2],
            "target_image_ids": [3, 4],
            "frame_image_ids": [5, 6],
            "future_image_ids": [7, 8],
            "future_action_ids": [9, 10],
            "num_past_frames": 2,
            "num_future_frames": 1,
            "past_actions": ["a", "b"],
            "future_action_segments": [[9, 10]],
        },
        {
            "pam_prompt_ids": [13, 14, 15],
            "reward_prompt_ids": [22, 23],
            "source_image_ids": [31, 32],
            "target_image_ids": [33, 34],
            "frame_image_ids": [35, 36],
            "future_image_ids": [37, 38],
            "future_action_ids": [39, 40],
            "num_past_frames": 1,
            "num_future_frames": 1,
            "past_actions": ["c"],
            "future_action_segments": [[39, 40]],
        },
    ]
    batch = module.collate_pam(examples, DummyTokenizer())
    assert batch["input_ids"].tolist() == [[0, 11, 12], [13, 14, 15]]
    assert batch["attention_mask"].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert batch["reward_prompt_ids"].tolist() == [[0, 21], [22, 23]]
    assert batch["reward_prompt_mask"].tolist() == [[0, 1], [1, 1]]
    assert torch.equal(batch["future_action_ids"][0], torch.tensor([9, 10]))
    assert batch["past_actions"] == [["a", "b"], ["c"]]
    assert batch["num_past_frames"] == [2, 1]
    assert torch.equal(batch["future_action_segments"][1][0], torch.tensor([39, 40]))


def test_idp_adapter_requires_future_actions_and_maps_argument():
    module = load_pam_module()

    class FakeIDP:
        def __init__(self):
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return torch.tensor([1.0])

    fake = FakeIDP()
    adapter = module.IDPFromFutureActions(fake)
    prompts = [torch.tensor([1])]
    completions = [torch.tensor([2])]
    future = [torch.tensor([3, 4])]
    out = adapter(prompts=prompts, completions=completions, future_action_ids=future)
    assert out.tolist() == [1.0]
    assert fake.calls[0]["action_input_ids"] is future
    with pytest.raises(KeyError, match="future_action_ids"):
        adapter(prompts=prompts, completions=completions)


def test_pam_role_validation_rejects_self_reward_and_shared_ref(tmp_path):
    module = load_pam_module()
    policy = str(tmp_path / "policy")
    reward = str(tmp_path / "reward")
    ref = str(tmp_path / "ref")
    module.validate_pam_checkpoint_roles(
        policy_path=policy, reward_path=reward, ref_path=ref
    )
    with pytest.raises(ValueError, match="distinct from policy"):
        module.validate_pam_checkpoint_roles(
            policy_path=policy, reward_path=policy, ref_path=ref
        )
    module.validate_pam_checkpoint_roles(
        policy_path=policy,
        reward_path=policy,
        ref_path=ref,
        allow_self_reward=True,
    )
    with pytest.raises(ValueError, match="separate checkpoints"):
        module.validate_pam_checkpoint_roles(
            policy_path=policy, reward_path=reward, ref_path=reward
        )
