from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo.pam_module import PAMRewardModule
from grpo_idp.reward_module import FDPRewardModule


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 5) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "a  b"


class FakeModel:
    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask):
        vocab = 32
        logits = torch.zeros(
            input_ids.shape[0], input_ids.shape[1], vocab, dtype=torch.float32
        )
        labels = input_ids[:, 1:]
        logits[:, :-1, :].scatter_(2, labels.unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=logits)

    def to(self, *args, **kwargs):
        return self


def make_pam():
    module = object.__new__(PAMRewardModule)
    module.tokenizer = FakeTokenizer()
    module.target_device = torch.device("cpu")
    module.pad_id = 0
    module.bos_id = 1
    module.eos_id = 2
    module.pam_instruction_tensor = torch.tensor([3, 4])
    module.model = FakeModel()
    return module


def test_pam_reward_shape_and_finite_in_both_modes():
    module = make_pam()
    prompts = [torch.tensor([5, 6]), torch.tensor([7, 8, 9])]

    generated = module(prompts=prompts, completions=[torch.tensor([10]), torch.tensor([11, 12])])
    true_mode = module(
        prompts=prompts,
        completions=[torch.tensor([10]), torch.tensor([11, 12])],
        action_input_ids=[torch.tensor([13]), torch.tensor([14])],
    )

    assert generated.shape == (2,)
    assert true_mode.shape == (2,)
    assert torch.isfinite(generated).all()
    assert torch.isfinite(true_mode).all()


def make_fdp():
    module = object.__new__(FDPRewardModule)
    module.tokenizer = FakeTokenizer()
    module.target_device = torch.device("cpu")
    module.pad_id = 0
    module.boi_id = 3
    module.eoi_id = 4
    module.bos_id = 1
    module.eos_id = 2
    module.fdp_instr_tensors = [torch.tensor([5]), torch.tensor([6])]
    module.newline_tensor = torch.tensor([7])
    module.model = FakeModel()
    return module


def test_fdp_reward_shape_with_multistep_frame_pairs():
    module = make_fdp()
    frames = torch.tensor([[10, 11], [12, 13], [16, 17]])

    rewards = module(
        source_image_ids=[frames[0]],
        target_image_ids=[frames[1]],
        completions=[torch.tensor([14, 15])],
        frame_image_ids=[frames],
        num_future_frames=[2],
        future_action_segments=[[torch.tensor([14]), torch.tensor([15])]],
    )

    assert rewards.shape == (1,)
    assert torch.isfinite(rewards).all()


class BiasedModel(FakeModel):
    def __call__(self, input_ids, attention_mask):
        vocab = 32
        logits = torch.zeros(
            input_ids.shape[0], input_ids.shape[1], vocab, dtype=torch.float32
        )
        logits[..., 3] = 5.0
        return SimpleNamespace(logits=logits)


def test_pam_reward_prefers_more_likely_true_action():
    module = make_pam()
    module.model = BiasedModel()
    common = dict(
        prompts=[torch.tensor([5])],
        completions=[torch.tensor([6])],
    )

    high = module(action_input_ids=[torch.tensor([3, 3])], **common)
    low = module(action_input_ids=[torch.tensor([4, 4])], **common)

    assert high.item() > low.item()


def test_fdp_reward_prefers_more_likely_target_frame():
    module = make_fdp()
    module.model = BiasedModel()
    frames = torch.tensor([[10, 11], [3, 3], [3, 3]])

    high = module(
        source_image_ids=[frames[0]],
        target_image_ids=[frames[1]],
        completions=[torch.tensor([14, 15])],
        frame_image_ids=[frames],
        num_future_frames=[2],
    )
    low_frames = torch.tensor([[10, 11], [4, 4], [4, 4]])
    low = module(
        source_image_ids=[low_frames[0]],
        target_image_ids=[low_frames[1]],
        completions=[torch.tensor([14, 15])],
        frame_image_ids=[low_frames],
        num_future_frames=[2],
    )

    assert high.item() > low.item()


def test_fdp_reward_prefers_explicit_action_segments():
    module = make_fdp()
    frames = torch.tensor([[10, 11], [12, 13], [16, 17]])

    def fail(*args, **kwargs):
        raise AssertionError("heuristic segment split should not run")

    module._action_segments = fail
    rewards = module(
        source_image_ids=[frames[0]],
        target_image_ids=[frames[1]],
        completions=[torch.tensor([14, 15])],
        frame_image_ids=[frames],
        num_future_frames=[2],
        future_action_segments=[[torch.tensor([14]), torch.tensor([15])]],
    )
    assert rewards.shape == (1,)
    assert torch.isfinite(rewards).all()
