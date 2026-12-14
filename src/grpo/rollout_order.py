from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


def interleave_generation_chunks(
    chunks: Sequence[Tuple[torch.Tensor, int]],
    batch_size: int,
    pad_value: float = 0,
) -> torch.Tensor:
    """Reorder chunked ``num_return_sequences`` outputs.

    ``generate(..., num_return_sequences=n)`` returns, for each prompt,
    its ``n`` generations contiguously.  When generations are produced in
    several chunks, simply concatenating chunks gives all prompts' chunk-0
    generations before chunk-1 generations.  The trainer expects
    ``[prompt0_g0..prompt0_gN, prompt1_g0..]``, so reorder by prompt.
    """
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    max_len = max(chunk.size(1) for chunk, _ in chunks)
    per_prompt: List[torch.Tensor] = []
    for prompt_idx in range(batch_size):
        pieces: List[torch.Tensor] = []
        for chunk, current_n in chunks:
            if chunk.size(0) != batch_size * current_n:
                raise ValueError(
                    "chunk batch dimension does not match batch_size * current_n"
                )
            start = prompt_idx * current_n
            piece = chunk[start : start + current_n]
            if piece.size(1) < max_len:
                piece = F.pad(piece, (0, max_len - piece.size(1)), value=pad_value)
            pieces.append(piece)
        per_prompt.append(torch.cat(pieces, dim=0))
    return torch.cat(per_prompt, dim=0)
