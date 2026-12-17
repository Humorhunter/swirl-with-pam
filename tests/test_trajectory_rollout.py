from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inference.trajectory_rollout import rollout_trajectory


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def encode(self, text, add_special_tokens=False):
        if text == "<eoi>":
            return [280]
        if text == "<eos>":
            return [2]
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(x) for x in ids if 0 < x < 128)


class FakePam:
    def generate(self, input_ids, **kwargs):
        completion = torch.tensor([[97]], dtype=torch.long)
        return SimpleNamespace(sequences=torch.cat([input_ids, completion], dim=1))


class FakeFdm:
    def generate(self, input_ids, **kwargs):
        completion = torch.tensor([[10, 11, 280]], dtype=torch.long)
        return SimpleNamespace(sequences=torch.cat([input_ids, completion], dim=1))


def test_pam_rollout_uses_generated_plan_and_returns_frames():
    result = rollout_trajectory(
        FakePam(),
        FakeFdm(),
        FakeTokenizer(),
        past_vq_tokens=[[10, 11], [12, 13]],
        past_actions=["a0"],
        gen_len=1,
        device=torch.device("cpu"),
        mode="pam",
    )
    assert result["mode"] == "pam"
    assert result["generated_action_plan"] == ["a"]
    assert result["generated_frames"] == [[10, 11]]
    assert result["num_generated_frames"] == 1


def test_teacher_forced_rollout_uses_supplied_actions():
    result = rollout_trajectory(
        None,
        FakeFdm(),
        FakeTokenizer(),
        past_vq_tokens=[[10, 11], [12, 13]],
        past_actions=["a0"],
        gen_len=1,
        device=torch.device("cpu"),
        mode="teacher_forced",
        teacher_forced_actions=["a1"],
    )
    assert result["generated_action_plan"] == ["a1"]
