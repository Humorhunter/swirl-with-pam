from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo.rollout_order import interleave_generation_chunks


def test_chunked_generations_are_ordered_by_prompt():
    # batch=2, generations=0,1 in first chunk and 2 in second chunk.
    # Each row is [prompt_id, generation_id, value].
    chunk0 = torch.tensor(
        [
            [0, 0, 10],
            [0, 1, 11],
            [1, 0, 20],
            [1, 1, 21],
        ]
    )
    chunk1 = torch.tensor(
        [
            [0, 2, 12],
            [1, 2, 22],
        ]
    )

    ordered = interleave_generation_chunks([(chunk0, 2), (chunk1, 1)], batch_size=2)

    assert ordered[:, 0].tolist() == [0, 0, 0, 1, 1, 1]
    assert ordered[:, 1].tolist() == [0, 1, 2, 0, 1, 2]


def test_chunks_with_different_lengths_are_right_padded():
    chunk0 = torch.tensor([[1, 2, 3], [4, 5, 6]])
    chunk1 = torch.tensor([[7], [8]])

    ordered = interleave_generation_chunks(
        [(chunk0, 1), (chunk1, 1)], batch_size=2, pad_value=-1
    )

    assert ordered.tolist() == [[1, 2, 3], [7, -1, -1], [4, 5, 6], [8, -1, -1]]
