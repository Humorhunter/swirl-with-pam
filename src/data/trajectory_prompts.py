"""Canonical prompt construction for trajectory FDM/IDM/PAM tasks.

Keeping these helpers in one module prevents the data builder, reward modules,
and evaluators from drifting apart.  All image placeholders are represented as
``<boi><image><eoi>`` and replaced with pre-tokenized VQ ids.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from utils import LIQUID_IMAGE_TOKEN_INDEX, tokenizer_image_token


def interleave_images(
    tokenizer,
    text_prompt: str,
    vq_tokens_list: Sequence[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Replace each ``<image>`` placeholder with its VQ token sequence."""
    text_ids = tokenizer_image_token(
        text_prompt, tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors="pt"
    )
    image_indices = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
    if len(image_indices) != len(vq_tokens_list):
        return None

    device = text_ids.device
    if vq_tokens_list:
        device = vq_tokens_list[0].device

    segments: List[torch.Tensor] = []
    previous = 0
    for index, image_index in enumerate(image_indices):
        segments.append(text_ids[previous:image_index].to(device=device))
        segments.append(
            vq_tokens_list[index]
            .to(device=device, dtype=torch.long)
            .reshape(-1)
        )
        previous = int(image_index) + 1
    segments.append(text_ids[previous:].to(device=device))
    return torch.cat(segments, dim=0)


def build_fdm_prompt(
    tokenizer,
    past_vq: Sequence[torch.Tensor],
    past_actions: Sequence[str],
    future_actions: Sequence[str],
) -> Optional[torch.Tensor]:
    """Build the FDM prompt with history and an explicit future action plan."""
    if len(past_vq) != len(past_actions) + 1:
        return None

    lines: List[str] = []
    for index in range(len(past_vq)):
        line = "<boi><image><eoi>"
        if index < len(past_actions):
            line += f"  Action: {past_actions[index]}"
        lines.append(line)

    if future_actions:
        lines.append("Future action plan: " + "  ".join(future_actions))
    lines.append("Predict the next observations:<boi>")

    return interleave_images(tokenizer, "\n".join(lines), past_vq)


def build_idm_prompt(tokenizer, all_vq: Sequence[torch.Tensor]) -> Optional[torch.Tensor]:
    """Build the IDM prompt from all observed frames."""
    prompt_text = "<boi><image><eoi>" * len(all_vq) + "\nInfer the actions:<eos>"
    return interleave_images(tokenizer, prompt_text, all_vq)


def build_pam_prompt(tokenizer, past_actions: Sequence[str]) -> torch.Tensor:
    """Build the PAM action-history prompt."""
    past_text = "  ".join(past_actions)
    prompt_text = f"Action history: {past_text}\nPredict the next actions:<eos>"
    return torch.tensor(
        tokenizer.encode(prompt_text, add_special_tokens=False), dtype=torch.long
    )


def eoi_id_from_tokenizer(tokenizer) -> int:
    """Return the tokenizer's <eoi> id, failing loudly when it is unavailable."""
    ids = tokenizer.encode("<eoi>", add_special_tokens=False)
    if not ids:
        raise ValueError("Tokenizer cannot encode <eoi>")
    return int(ids[-1])


def flat_future_image_ids(
    future_vq: Sequence[torch.Tensor], eoi_id: int
) -> List[int]:
    """Flatten future frame VQ ids with a trailing <eoi> per frame."""
    parts: List[int] = []
    for frame in future_vq:
        parts.extend(int(x) for x in frame.tolist())
        parts.append(int(eoi_id))
    return parts


def split_frame_tokens(
    ids: Sequence[int],
    frame_token_length: int = 1024,
    eoi_id: Optional[int] = None,
) -> List[List[int]]:
    """Split a generated image sequence into frames.

    When ``eoi_id`` is supplied, trailing special tokens are removed and frame
    boundaries are recovered from the marker.  Otherwise the sequence is split
    mechanically by ``frame_token_length``.
    """
    values = [int(x) for x in ids]
    if eoi_id is not None and int(eoi_id) in values:
        frames: List[List[int]] = []
        current: List[int] = []
        for value in values:
            if value == int(eoi_id):
                if current:
                    frames.append(current)
                    current = []
            else:
                current.append(value)
        if current:
            frames.append(current)
        return frames

    return [
        values[start : start + frame_token_length]
        for start in range(0, len(values), frame_token_length)
        if len(values[start : start + frame_token_length]) == frame_token_length
    ]
