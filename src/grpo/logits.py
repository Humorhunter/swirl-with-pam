"""Logits processors for frame-structured image generation."""

from __future__ import annotations

import torch
from transformers import LogitsProcessor


class FrameEoiLogitsProcessor(LogitsProcessor):
    """Constrain generation to ``1024 image tokens + <eoi>`` per frame.

    The processor is stateful only in the sense that it needs the padded prompt
    length.  A fresh instance must be constructed for each ``generate`` call.
    """

    def __init__(
        self,
        prompt_length: int,
        eoi_id: int,
        start_idx: int = 256000,
        token_count: int = 8192,
        frame_token_length: int = 1024,
    ):
        if prompt_length < 0:
            raise ValueError("prompt_length must be non-negative")
        if frame_token_length < 1:
            raise ValueError("frame_token_length must be >= 1")
        if eoi_id < 0:
            raise ValueError("eoi_id must be non-negative")

        self.prompt_length = int(prompt_length)
        self.eoi_id = int(eoi_id)
        self.start_idx = int(start_idx)
        self.end_idx = int(start_idx) + int(token_count)
        self.frame_token_length = int(frame_token_length)
        self.filter_value = -float("inf")

    def _mask_image_step(self, scores: torch.FloatTensor) -> None:
        if scores.shape[1] > self.start_idx:
            scores[:, : self.start_idx] = self.filter_value
        if scores.shape[1] > self.end_idx:
            scores[:, self.end_idx :] = self.filter_value
        if self.eoi_id < scores.shape[1]:
            scores[:, self.eoi_id] = self.filter_value

    def _mask_eoi_step(self, scores: torch.FloatTensor) -> None:
        if self.eoi_id >= scores.shape[1]:
            raise ValueError(
                f"<eoi> id {self.eoi_id} is outside the logits vocab "
                f"({scores.shape[1]})"
            )
        scores[:, :] = self.filter_value
        scores[:, self.eoi_id] = 0.0

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        step = int(input_ids.shape[1]) - self.prompt_length
        if step < 0:
            return scores

        position = step % (self.frame_token_length + 1)
        if position < self.frame_token_length:
            self._mask_image_step(scores)
        else:
            self._mask_eoi_step(scores)
        return scores
