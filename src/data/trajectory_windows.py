"""Pure trajectory window construction and validation.

Timeline convention
-------------------
A transition is ``T_i = (O_i, A_i, O_{i+1})``. ``A_i`` maps ``frame_from``
to ``frame_to``.  A window with ``C`` past transitions and ``N`` future
transitions uses::

    T_s ... T_{s+C+N-1}
    O_s ... O_{s+C+N}
    A_s ... A_{s+C+N-1}

The three task views are::

    FDM: O_s..O_{s+C}, A_s..A_{s+C+N-1} -> O_{s+C+1}..O_{s+C+N}
    IDM: O_s..O_{s+C+N}                -> A_{s+C}..A_{s+C+N-1}
    PAM: A_s..A_{s+C-1}                -> A_{s+C}..A_{s+C+N-1}

This module intentionally has no dependency on images, tokenizers, or
HuggingFace datasets so the timeline can be unit-tested cheaply.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Transition:
    """A single physical transition ``(O_i, A_i, O_{i+1})``."""

    transition_id: str
    run_id: str
    frame_from: int
    frame_to: int
    action: str
    split: str
    step: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.transition_id:
            raise ValueError("transition_id must be non-empty")
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if not self.action.strip():
            raise ValueError(f"empty action for {self.transition_id}")
        if self.frame_from == self.frame_to:
            raise ValueError(f"frame_from == frame_to for {self.transition_id}")


@dataclass(frozen=True)
class TrajectoryWindow:
    """A fully aligned, split-pure trajectory window."""

    run_id: str
    window_start: int
    split: str
    context_len: int
    gen_len: int
    transition_ids: Tuple[str, ...]
    past_obs_frames: Tuple[int, ...]
    future_obs_frames: Tuple[int, ...]
    past_actions: Tuple[str, ...]
    future_actions: Tuple[str, ...]

    @property
    def all_obs_frames(self) -> Tuple[int, ...]:
        return self.past_obs_frames + self.future_obs_frames

    @property
    def all_actions(self) -> Tuple[str, ...]:
        return self.past_actions + self.future_actions

    @property
    def transition_id(self) -> str:
        return f"{self.run_id}__s{self.window_start}"


def _group_by_run(transitions: Iterable[Transition]) -> Dict[str, List[Transition]]:
    grouped: Dict[str, List[Transition]] = defaultdict(list)
    for transition in transitions:
        grouped[transition.run_id].append(transition)

    for run_id, items in grouped.items():
        if all(item.step is not None for item in items):
            items.sort(key=lambda item: int(item.step))
        else:
            items.sort(key=lambda item: item.frame_from)
    return dict(grouped)


def _validate_chunk(
    chunk: Sequence[Transition],
) -> Optional[str]:
    """Return a skip reason, or None when the chunk is usable."""
    if not chunk:
        return "empty_chunk"

    split = chunk[0].split
    if any(item.split != split for item in chunk):
        return "mixed_split"

    expected_from = chunk[0].frame_from
    for item in chunk:
        if item.frame_from != expected_from:
            return "non_contiguous_frames"
        expected_from = item.frame_to
    return None


def build_windows(
    transitions: Iterable[Transition],
    context_len: int,
    gen_len: int,
    *,
    strict: bool = True,
    stats: Optional[Mapping[str, int]] = None,
) -> List[TrajectoryWindow]:
    """Build aligned windows from transitions.

    Parameters
    ----------
    transitions:
        All transitions. Ordering do not matter; they are grouped by run and
        sorted by ``step`` (when available) or ``frame_from``.
    context_len, gen_len:
        Number of past and future transitions. Both must be >= 1.
    strict:
        Raise on malformed runs/windows. If False, malformed windows are
        skipped and the reason is counted in ``stats``.
    stats:
        Optional mutable mapping used to accumulate skip reasons. It is only
        used when ``strict=False``.

    Returns
    -------
    list[TrajectoryWindow]
        Windows in deterministic run order (sorted by run id), then window
        start order.
    """

    if context_len < 1 or gen_len < 1:
        raise ValueError("context_len and gen_len must both be >= 1")
    if stats is None:
        stats = {}

    grouped = _group_by_run(transitions)
    windows: List[TrajectoryWindow] = []

    for run_id in sorted(grouped):
        run = grouped[run_id]
        total = context_len + gen_len
        if len(run) < total:
            if strict:
                raise ValueError(
                    f"run {run_id} has {len(run)} transitions, need at least {total}"
                )
            stats["too_short"] = stats.get("too_short", 0) + 1
            continue

        for start in range(len(run) - total + 1):
            chunk = run[start : start + total]
            reason = _validate_chunk(chunk)
            if reason is not None:
                if strict:
                    raise ValueError(f"run {run_id} start {start}: {reason}")
                stats[reason] = stats.get(reason, 0) + 1
                continue

            past = chunk[:context_len]
            future = chunk[context_len:]

            # O_s plus every past transition's frame_to: O_s..O_{s+C}.
            past_obs = (past[0].frame_from,) + tuple(item.frame_to for item in past)
            # Every future transition's frame_to: O_{s+C+1}..O_{s+C+N}.
            future_obs = tuple(item.frame_to for item in future)

            window = TrajectoryWindow(
                run_id=run_id,
                window_start=start,
                split=chunk[0].split,
                context_len=context_len,
                gen_len=gen_len,
                transition_ids=tuple(item.transition_id for item in chunk),
                past_obs_frames=past_obs,
                future_obs_frames=future_obs,
                past_actions=tuple(item.action for item in past),
                future_actions=tuple(item.action for item in future),
            )
            windows.append(window)

    return windows
