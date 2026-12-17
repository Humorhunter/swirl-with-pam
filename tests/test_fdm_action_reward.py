from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo.fdm_reward import FDMActionRewardModule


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


class FakeModel:
    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask):
        vocab = 290
        logits = torch.zeros(
            input_ids.shape[0], input_ids.shape[1], vocab, dtype=torch.float32
        )
        labels = input_ids[:, 1:]
        logits[:, :-1, :].scatter_(2, labels.unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=logits)

    def to(self, *args, **kwargs):
        return self


class BiasedModel(FakeModel):
    def __call__(self, input_ids, attention_mask):
        logits = torch.zeros(
            input_ids.shape[0], input_ids.shape[1], 290, dtype=torch.float32
        )
        logits[..., 20] = 5.0
        logits[..., 21] = 5.0
        logits[..., 280] = 5.0
        return SimpleNamespace(logits=logits)


def make_module(model=None):
    module = object.__new__(FDMActionRewardModule)
    module.tokenizer = FakeTokenizer()
    module.target_device = torch.device("cpu")
    module.pad_id = 0
    module.eoi_id = 280
    module.frame_token_length = 1024
    module.model = model or FakeModel()
    return module


def make_inputs(future_ids):
    frames = torch.tensor([[10, 11], [12, 13], future_ids[:2]])
    return dict(
        completions=[torch.tensor([97])],
        frame_image_ids=[frames],
        future_image_ids=[future_ids],
        num_past_frames=[2],
        num_future_frames=[1],
        past_actions=[["pick up"]],
    )


def test_fdm_action_reward_shape_and_finite():
    module = make_module()
    rewards = module(**make_inputs(torch.tensor([20, 21, 280])))
    assert rewards.shape == (1,)
    assert torch.isfinite(rewards).all()


def test_fdm_action_reward_prefers_likely_future_frame():
    module = make_module(BiasedModel())
    high = module(**make_inputs(torch.tensor([20, 21, 280])))
    low = module(**make_inputs(torch.tensor([30, 31, 280])))
    assert high.item() > low.item()


def test_fdm_action_reward_requires_fdm_fields():
    module = make_module()
    try:
        module(completions=[torch.tensor([97])])
    except KeyError as exc:
        assert "frame_image_ids" in str(exc)
    else:
        raise AssertionError("expected KeyError")
