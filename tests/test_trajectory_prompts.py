from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.trajectory_prompts import (
    build_fdm_prompt,
    build_idm_prompt,
    build_pam_prompt,
    eoi_id_from_tokenizer,
    flat_future_image_ids,
    split_frame_tokens,
)


class CharTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def encode(self, text, add_special_tokens=False):
        if text == "<eoi>":
            return [300]
        if text == "<eos>":
            return [2]
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(x) for x in ids if 0 < x < 128)


def test_flat_future_image_ids_has_one_eoi_per_frame():
    frames = [torch.tensor([10, 11]), torch.tensor([12, 13])]
    assert flat_future_image_ids(frames, 300) == [10, 11, 300, 12, 13, 300]


def test_fdm_prompt_contains_future_action_plan_and_frames():
    tokenizer = CharTokenizer()
    prompt = build_fdm_prompt(
        tokenizer,
        [torch.tensor([1000, 1001]), torch.tensor([1002, 1003])],
        ["a0"],
        ["a1", "a2"],
    )
    assert prompt is not None
    text = tokenizer.decode(prompt.tolist())
    assert "Future action plan: a1  a2" in text
    assert prompt.tolist().count(1000) == 1
    assert 1000 in prompt.tolist() and 1003 in prompt.tolist()


def test_idm_and_pam_prompts_match_expected_contract():
    tokenizer = CharTokenizer()
    idm = build_idm_prompt(tokenizer, [torch.tensor([10, 11]), torch.tensor([12, 13])])
    assert idm is not None
    assert "Infer the actions:<eos>" in tokenizer.decode(idm.tolist())

    pam = build_pam_prompt(tokenizer, ["a0", "a1"])
    assert "Action history: a0  a1" in tokenizer.decode(pam.tolist())


def test_split_frame_tokens_uses_eoi_and_mechanical_fallback():
    assert split_frame_tokens([1, 2, 300, 3, 4, 300], 2, 300) == [[1, 2], [3, 4]]
    assert split_frame_tokens([1, 2, 3, 4], 2, None) == [[1, 2], [3, 4]]
    assert eoi_id_from_tokenizer(CharTokenizer()) == 300


def test_fdm_prompt_without_plan_omits_plan_line():
    tokenizer = CharTokenizer()
    prompt = build_fdm_prompt(
        tokenizer,
        [torch.tensor([1000, 1001]), torch.tensor([1002, 1003])],
        ["a0"],
        [],
    )
    assert prompt is not None
    text = tokenizer.decode(prompt.tolist())
    assert "Future action plan:" not in text
