from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo.logits import FrameEoiLogitsProcessor


def make_scores():
    return torch.zeros((1, 10), dtype=torch.float32)


def test_processor_masks_image_steps_and_forces_eoi_at_boundary():
    processor = FrameEoiLogitsProcessor(
        prompt_length=5,
        eoi_id=9,
        start_idx=2,
        token_count=4,
        frame_token_length=3,
    )
    # step 0 -> image position
    scores = processor(torch.zeros((1, 5), dtype=torch.long), make_scores())
    assert torch.isneginf(scores[0, 0])
    assert torch.isneginf(scores[0, 1])
    assert torch.isfinite(scores[0, 2])
    assert torch.isfinite(scores[0, 5])
    assert torch.isneginf(scores[0, 9])

    # step 3 -> eoi position
    scores = processor(torch.zeros((1, 8), dtype=torch.long), make_scores())
    assert torch.isneginf(scores[0, 2])
    assert scores[0, 9] == 0.0


def test_processor_resets_for_second_frame():
    processor = FrameEoiLogitsProcessor(
        prompt_length=5,
        eoi_id=9,
        start_idx=2,
        token_count=4,
        frame_token_length=3,
    )
    # step 4 is the first image token of frame 2
    scores = processor(torch.zeros((1, 9), dtype=torch.long), make_scores())
    assert torch.isfinite(scores[0, 2])
    assert torch.isneginf(scores[0, 9])
