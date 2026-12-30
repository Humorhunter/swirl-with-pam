from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.trajectory.plan_controls import (
    STATIC_NOOP_ACTION,
    invalid_plan_actions,
    make_variant_plans,
)


class LengthTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))


def sample(run_id, transition_id, future, past=("p0",)):
    return {
        "run_id": run_id,
        "transition_id": transition_id,
        "past_actions": list(past),
        "future_actions": list(future),
    }


def test_bank_controls_exclude_same_run_and_are_deterministic():
    target = sample("r0", "t0", ["a", "b", "c"])
    bank = [
        target,
        sample("r0", "t1", ["x", "y", "z"]),
        sample("r1", "t2", ["short"]),
        sample("r2", "t3", ["medium medium medium"]),
    ]
    first = make_variant_plans(
        target,
        plan_bank=bank,
        seed=7,
        tokenizer=LengthTokenizer(),
        controls=["shuffled", "length_matched"],
    )
    second = make_variant_plans(
        target,
        plan_bank=bank,
        seed=7,
        tokenizer=LengthTokenizer(),
        controls=["shuffled", "length_matched"],
    )
    assert first == second
    assert first["shuffled"] != ["x", "y", "z"]
    assert first["length_matched"] == ["short"]
    assert set(first) == {"true", "copy", "noop", "shuffled", "length_matched"}


def test_plan_controls_cover_identity_noop_perturbations_and_empty_plan():
    target = sample("r0", "t0", ["pick", "place"])
    plans = make_variant_plans(
        target,
        noop_text="no change",
        controls=["no_plan", "copy", "noop", "perturb_1", "perturb_2"],
    )
    assert plans["no_plan"] == []
    assert plans["copy"] == ["p0", "p0"]
    assert plans["noop"] == ["no change", "no change"]
    assert plans["perturb_1"] != target["future_actions"]
    assert plans["perturb_2"] != target["future_actions"]
    assert plans["perturb_1"] != plans["perturb_2"]
    assert plans["perturb_1"] != plans["noop"] or plans["perturb_2"] != plans["noop"]


def test_single_step_sample_omits_perturbation_controls():
    target = sample("r0", "t0", ["pick"])
    plans = make_variant_plans(target, noop_text="no change", controls=["perturb_1"])
    assert "perturb_1" not in plans
    assert plans["copy"] == ["p0"]


def test_nested_perturbations_corrupt_one_then_two_actions():
    target = sample("r0", "t0", ["pick", "place"])
    plans = make_variant_plans(
        target,
        noop_text="no change",
        controls=["perturb_1", "perturb_2"],
        nested_perturbations=True,
    )
    assert plans["perturb_1"] == ["pick", "no change"]
    assert plans["perturb_2"] == ["no change", "no change"]
    assert plans["perturb_1"] != plans["perturb_2"]


def _json_action(n_moved=1, max_disp=0.01, avg_speed=0.02, n_toppled=0, label="forward", direction=(0.0, 1.0)):
    return json.dumps(
        {
            "n_moved": n_moved,
            "max_disp": max_disp,
            "avg_speed": avg_speed,
            "n_toppled": n_toppled,
            "dir": list(direction),
            "dir_label": label,
            "summary": (
                f"{n_moved} dominoes move, {n_toppled} topple, cascade toward "
                f"{label}, max displacement {max_disp}m, avg speed {avg_speed} m/s."
            ),
        }
    )


def test_static_json_noop_and_nested_controls_are_schema_valid():
    a0 = _json_action(1, 0.01, 0.02)
    a1 = _json_action(2, 0.03, 0.04, n_toppled=1)
    target = sample(
        "r0",
        "t0",
        [a0, a1],
        past=[_json_action(1, 0.005, 0.01)],
    )
    bank = [
        target,
        sample(
            "r1",
            "t1",
            [_json_action(3, 0.05, 0.06), _json_action(4, 0.07, 0.08)],
            past=[_json_action(1, 0.005, 0.01)],
        ),
    ]
    plans = make_variant_plans(
        target,
        plan_bank=bank,
        noop_text=STATIC_NOOP_ACTION,
        controls=[
            "true",
            "copy",
            "noop",
            "shuffled",
            "length_matched",
            "perturb_1",
            "perturb_2",
        ],
        nested_perturbations=True,
    )
    assert plans["noop"] == [STATIC_NOOP_ACTION, STATIC_NOOP_ACTION]
    assert plans["perturb_1"] == [a0, STATIC_NOOP_ACTION]
    assert plans["perturb_2"] == [STATIC_NOOP_ACTION, STATIC_NOOP_ACTION]
    assert invalid_plan_actions(plans) == []


def test_static_true_action_gets_schema_valid_distinct_perturbations():
    target = sample(
        "r0",
        "t0",
        [STATIC_NOOP_ACTION, STATIC_NOOP_ACTION],
        past=[STATIC_NOOP_ACTION],
    )
    plans = make_variant_plans(
        target,
        noop_text=STATIC_NOOP_ACTION,
        controls=["perturb_1", "perturb_2"],
        nested_perturbations=True,
    )
    assert plans["perturb_1"] != plans["perturb_2"]
    assert plans["perturb_1"] != target["future_actions"]
    assert plans["perturb_2"] != target["future_actions"]
    assert invalid_plan_actions(plans) == []


def test_bank_controls_skip_candidate_with_identical_true_actions():
    target = sample("r0", "t0", ["a", "b"], past=["p"])
    bank = [
        target,
        sample("r1", "t1", ["a", "b"]),
        sample("r2", "t2", ["c", "d"]),
    ]
    plans = make_variant_plans(
        target,
        plan_bank=bank,
        seed=7,
        tokenizer=LengthTokenizer(),
        controls=["shuffled", "length_matched"],
    )
    assert plans["shuffled"] == ["c", "d"]
    assert plans["length_matched"] == ["c", "d"]
