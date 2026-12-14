from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo_idp.reward_module import FDPRewardModule


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "open the drawer  move left"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_frame_pairs_use_last_n_transitions():
    frames = torch.arange(12).reshape(6, 2)
    pairs = FDPRewardModule._frame_pairs(frames, n_future=2)

    assert [src.tolist() for src, _ in pairs] == [[6, 7], [8, 9]]
    assert [tgt.tolist() for _, tgt in pairs] == [[8, 9], [10, 11]]


def test_action_segments_split_on_double_space():
    module = object.__new__(FDPRewardModule)
    module.tokenizer = FakeTokenizer()

    segments = module._action_segments(torch.tensor([1, 2]), n=2)

    assert len(segments) == 2
    assert torch.equal(segments[0], torch.tensor([ord(c) for c in "open the drawer"]))
    assert torch.equal(segments[1], torch.tensor([ord(c) for c in "move left"]))


def test_action_segments_fall_back_when_boundaries_do_not_match():
    module = object.__new__(FDPRewardModule)
    module.tokenizer = FakeTokenizer()
    action = torch.tensor([1, 2])

    assert module._action_segments(action, n=3) == [action]


def test_frame_pairs_rejects_single_flat_frame_sequence():
    frames = torch.arange(1024)
    assert FDPRewardModule._frame_pairs(frames, n_future=1) == []
