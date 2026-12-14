from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.trajectory_windows import Transition, build_windows


def make_run(count: int = 8, split: str = "train"):
    return [
        Transition(
            transition_id=f"run0__t{i}",
            run_id="run0",
            frame_from=i,
            frame_to=i + 1,
            action=f"a{i}",
            split=split,
            step=i,
        )
        for i in range(count)
    ]


def test_window_alignment_c3_n2():
    windows = build_windows(make_run(8), context_len=3, gen_len=2)

    assert len(windows) == 4
    w = windows[0]

    assert w.transition_ids == (
        "run0__t0",
        "run0__t1",
        "run0__t2",
        "run0__t3",
        "run0__t4",
    )
    assert w.past_obs_frames == (0, 1, 2, 3)
    assert w.future_obs_frames == (4, 5)
    assert w.past_actions == ("a0", "a1", "a2")
    assert w.future_actions == ("a3", "a4")

    # IDM: A_3 bridges O_3 -> O_4, A_4 bridges O_4 -> O_5.
    assert w.past_obs_frames[-1] == 3
    assert w.future_obs_frames[0] == 4
    assert w.future_actions[0] == "a3"
    assert w.future_actions[-1] == "a4"
    assert w.future_obs_frames[-1] == 5


def test_last_window_uses_last_transition():
    windows = build_windows(make_run(8), context_len=3, gen_len=2)
    w = windows[-1]

    assert w.window_start == 3
    assert w.transition_ids == (
        "run0__t3",
        "run0__t4",
        "run0__t5",
        "run0__t6",
        "run0__t7",
    )
    assert w.past_obs_frames == (3, 4, 5, 6)
    assert w.future_obs_frames == (7, 8)
    assert w.past_actions == ("a3", "a4", "a5")
    assert w.future_actions == ("a6", "a7")


def test_c_plus_n_equal_transition_count_gives_one_window():
    windows = build_windows(make_run(5), context_len=3, gen_len=2)
    assert len(windows) == 1
    assert windows[0].future_obs_frames == (4, 5)


def test_too_short_run_is_skipped_or_raises():
    with pytest.raises(ValueError):
        build_windows(make_run(4), context_len=3, gen_len=2)

    stats = {}
    assert build_windows(
        make_run(4), context_len=3, gen_len=2, strict=False, stats=stats
    ) == []
    assert stats["too_short"] == 1


def test_mixed_split_is_rejected():
    transitions = make_run(8)
    transitions[4] = Transition(
        transition_id="run0__t4",
        run_id="run0",
        frame_from=4,
        frame_to=5,
        action="a4",
        split="val",
        step=4,
    )

    with pytest.raises(ValueError, match="mixed_split"):
        build_windows(transitions, context_len=3, gen_len=2)

    stats = {}
    windows = build_windows(
        transitions, context_len=3, gen_len=2, strict=False, stats=stats
    )
    assert windows == []
    assert stats["mixed_split"] == 4


def test_non_contiguous_frames_are_rejected():
    transitions = make_run(8)
    transitions[3] = Transition(
        transition_id="run0__t3",
        run_id="run0",
        frame_from=4,
        frame_to=5,
        action="a3",
        split="train",
        step=3,
    )

    with pytest.raises(ValueError, match="non_contiguous_frames"):
        build_windows(transitions, context_len=3, gen_len=2)
