"""Shared deterministic plan controls for PAM evaluation and reward audits."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

PLAN_VARIANTS = (
    "true",
    "copy",
    "noop",
    "no_plan",
    "shuffled",
    "length_matched",
    "perturb_1",
    "perturb_2",
)
SCORED_PLAN_VARIANTS = tuple(v for v in PLAN_VARIANTS if v != "no_plan")
BASELINE_VARIANTS = ("copy", "noop", "shuffled", "length_matched")
PERTURBATION_VARIANTS = ("perturb_1", "perturb_2")
ACTION_SCHEMA_KEYS = (
    "n_moved",
    "max_disp",
    "avg_speed",
    "n_toppled",
    "dir",
    "dir_label",
    "summary",
)
STATIC_NOOP_ACTION = (
    '{"n_moved": 0, "max_disp": 0.0, "avg_speed": 0.0, "n_toppled": 0, '
    '"dir": [0.0, 0.0], "dir_label": "static", '
    '"summary": "Scene is static, no motion observed between the two frames."}'
)
_FALLBACK_NONSTATIC_ACTION = (
    '{"n_moved": 1, "max_disp": 0.0001, "avg_speed": 0.0001, "n_toppled": 0, '
    '"dir": [0.0, 1.0], "dir_label": "forward", '
    '"summary": "1 dominoes move, 0 topple, cascade toward forward, '
    'max displacement 0.0001m, avg speed 0.0001 m/s."}'
)


def is_schema_valid_action(action: Any) -> bool:
    """Return whether ``action`` is a schema-compatible JSON action string."""
    try:
        payload = json.loads(str(action))
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or tuple(payload) != ACTION_SCHEMA_KEYS:
        return False
    if not isinstance(payload.get("summary"), str):
        return False
    if not isinstance(payload.get("dir_label"), str):
        return False
    direction = payload.get("dir")
    if not isinstance(direction, list) or len(direction) != 2:
        return False
    for key in ("n_moved", "n_toppled"):
        value = payload.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
    for key in ("max_disp", "avg_speed"):
        value = payload.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
    return True


def invalid_plan_actions(plans: Mapping[str, Sequence[str]]) -> List[str]:
    invalid: List[str] = []
    for plan in plans.values():
        for action in plan:
            if not is_schema_valid_action(action):
                invalid.append(str(action))
    return invalid


def _to_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def plan_text(actions: Sequence[str]) -> str:
    return "  ".join(str(action) for action in actions)


def plan_token_length(actions: Sequence[str], tokenizer=None) -> int:
    text = plan_text(actions)
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text)


def _rank(seed: int, sample: Mapping[str, Any], candidate: Mapping[str, Any]) -> str:
    sample_id = str(sample.get("transition_id") or sample.get("run_id") or "")
    candidate_id = str(candidate.get("transition_id") or candidate.get("run_id") or "")
    return hashlib.sha256(
        f"{int(seed)}:{sample_id}:{candidate_id}".encode("utf-8")
    ).hexdigest()


def select_bank_plan(
    sample: Mapping[str, Any],
    plan_bank: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    seed: int = 42,
    tokenizer=None,
    length_fn: Optional[Callable[[Sequence[str]], int]] = None,
) -> List[str]:
    """Select a deterministic plan from another run in the fixed bank."""
    sample_run = sample.get("run_id")
    sample_id = sample.get("transition_id")
    candidates = []
    for candidate in plan_bank:
        if candidate is sample:
            continue
        if sample_run is not None and candidate.get("run_id") == sample_run:
            continue
        if sample_id is not None and candidate.get("transition_id") == sample_id:
            continue
        actions = [str(x) for x in _to_list(candidate.get("future_actions"))]
        target_actions = [str(x) for x in _to_list(sample.get("future_actions"))]
        if actions and actions != target_actions:
            candidates.append({**candidate, "_actions": actions})
    if not candidates:
        raise ValueError(
            f"plan bank has no other-run plan for {sample.get('transition_id')!r}"
        )
    if mode == "shuffled":
        chosen = min(candidates, key=lambda c: _rank(seed, sample, c))
        return list(chosen["_actions"])

    if mode != "length_matched":
        raise ValueError(f"unknown bank plan mode: {mode!r}")
    target_actions = [str(x) for x in _to_list(sample.get("future_actions"))]
    length = length_fn or (lambda actions: plan_token_length(actions, tokenizer))
    target_length = length(target_actions)
    chosen = min(
        candidates,
        key=lambda c: (
            abs(length(c["_actions"]) - target_length),
            _rank(seed, sample, c),
        ),
    )
    return list(chosen["_actions"])


def _action_length(action: str, tokenizer=None) -> int:
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(str(action), add_special_tokens=False))
        except Exception:
            pass
    return len(str(action))


def _select_distractor_action(
    original: str,
    replacement_pool: Sequence[str],
    *,
    position: int,
    seed: int,
) -> str:
    original_text = str(original)
    candidates = [
        str(candidate)
        for candidate in replacement_pool
        if str(candidate) != original_text
        and is_schema_valid_action(candidate)
    ]
    if candidates:
        target_length = _action_length(original_text)
        return min(
            candidates,
            key=lambda candidate: (
                abs(_action_length(candidate) - target_length),
                hashlib.sha256(
                    f"{int(seed)}:{int(position)}:{original_text}:{candidate}".encode(
                        "utf-8"
                    )
                ).hexdigest(),
            ),
        )
    if original_text != _FALLBACK_NONSTATIC_ACTION:
        return _FALLBACK_NONSTATIC_ACTION
    if original_text != STATIC_NOOP_ACTION:
        return STATIC_NOOP_ACTION
    raise ValueError("no schema-valid distractor action available")


def _corrupted_action(
    action: str,
    noop_text: str,
    tag: str,
    replacement_pool: Sequence[str] = (),
) -> str:
    text = str(action)
    if text != noop_text:
        return noop_text
    for candidate in replacement_pool:
        candidate_text = str(candidate)
        if candidate_text not in {text, noop_text} and is_schema_valid_action(candidate_text):
            return candidate_text
    if noop_text == STATIC_NOOP_ACTION:
        return _FALLBACK_NONSTATIC_ACTION
    return f"{noop_text} [{tag}]"


def _perturbation_plans(
    future: Sequence[str],
    *,
    noop_text: str,
    nested: bool = False,
    replacement_pool: Sequence[str] = (),
    perturbation_replacement: str = "noop",
    tokenizer=None,
    seed: int = 42,
) -> Dict[str, List[str]]:
    if perturbation_replacement not in {"noop", "distractor"}:
        raise ValueError(
            f"unknown perturbation_replacement: {perturbation_replacement!r}"
        )
    if len(future) < 2:
        return {}
    if nested:
        # Nested severity: perturb_1 corrupts the final action; perturb_2
        # corrupts the final two actions.  Replacements preserve the action
        # schema for valid JSON controls.
        p1 = list(future)
        p2 = list(future)
        if perturbation_replacement == "distractor":
            needed_indices = [len(future) - 1]
            if len(future) >= 2:
                needed_indices.append(len(future) - 2)
            replacements = {
                index: _select_distractor_action(
                    future[index],
                    replacement_pool,
                    position=index,
                    seed=seed,
                )
                for index in sorted(set(needed_indices))
            }
            p1[-1] = replacements[len(future) - 1]
            for index in range(max(0, len(future) - 2), len(future)):
                p2[index] = replacements[index]
        else:
            p1[-1] = _corrupted_action(
                p1[-1], noop_text, "perturb_1", replacement_pool
            )
            for index in range(max(0, len(future) - 2), len(future)):
                p2[index] = _corrupted_action(
                    p2[index], noop_text, "perturb_2", replacement_pool
                )
        if p1 == list(future) or p2 == list(future) or p1 == p2:
            raise ValueError("could not construct distinct nested perturbation plans")
        return {"perturb_1": p1, "perturb_2": p2}

    if perturbation_replacement == "distractor":
        p1 = list(future)
        p2 = list(future)
        p1[-1] = _select_distractor_action(
            future[-1], replacement_pool, position=len(future) - 1, seed=seed
        )
        p2[0] = _select_distractor_action(
            future[0], replacement_pool, position=0, seed=seed
        )
        if p1 == list(future) or p2 == list(future) or p1 == p2:
            raise ValueError("could not construct distinct perturbation plans")
        return {"perturb_1": p1, "perturb_2": p2}

    p1 = list(future)
    p2 = list(future)
    p1[-1] = _corrupted_action(p1[-1], noop_text, "perturb_1", replacement_pool)
    p2[0] = _corrupted_action(p2[0], noop_text, "perturb_2", replacement_pool)
    if p1 == p2:
        p2[0] = _corrupted_action(
            p1[-1], noop_text, "perturb_2", replacement_pool
        )
    if p1 == list(future) or p2 == list(future) or p1 == p2:
        raise ValueError("could not construct distinct perturbation plans")
    return {"perturb_1": p1, "perturb_2": p2}


def make_variant_plans(
    sample: Mapping[str, Any],
    shuffled_future: Optional[Sequence[str]] = None,
    *,
    noop_text: str = "no change",
    plan_bank: Optional[Sequence[Mapping[str, Any]]] = None,
    seed: int = 42,
    tokenizer=None,
    include_no_plan: bool = True,
    controls: Optional[Sequence[str]] = None,
    nested_perturbations: bool = False,
    perturbation_replacement: str = "noop",
) -> Dict[str, List[str]]:
    """Return all shared plan controls for one sample.

    ``plan_bank`` should contain other windows (validation or frozen test
    bank).  With a bank, shuffled and length-matched controls are chosen
    deterministically from another run.  The direct ``shuffled_future``
    argument is retained for legacy callers and tests.  ``controls`` limits
    which variants are materialized so callers need only supply a bank when a
    bank-backed control is requested.
    """
    past = [str(action) for action in _to_list(sample.get("past_actions"))]
    future = [str(action) for action in _to_list(sample.get("future_actions"))]
    if not future:
        raise ValueError(
            f"sample {sample.get('transition_id')!r} has no future_actions for plan controls"
        )
    num_future = len(future)
    copy_action = past[-1] if past else str(noop_text)
    plans: Dict[str, List[str]] = {
        "true": future,
        "copy": [copy_action] * num_future,
        "noop": [str(noop_text)] * num_future,
    }
    requested = set(controls) if controls is not None else None
    if include_no_plan and (requested is None or "no_plan" in requested):
        plans["no_plan"] = []

    bank_modes = {"shuffled", "length_matched"}
    needs_bank = requested is None or bool(requested & bank_modes)
    if needs_bank:
        if plan_bank is not None:
            for mode in ("shuffled", "length_matched"):
                if requested is None or mode in requested:
                    plans[mode] = select_bank_plan(
                        sample,
                        plan_bank,
                        mode=mode,
                        seed=seed,
                        tokenizer=tokenizer,
                    )
        elif shuffled_future is not None:
            shuffled = [str(action) for action in shuffled_future][:num_future]
            if len(shuffled) < num_future:
                shuffled.extend(str(noop_text) for _ in range(num_future - len(shuffled)))
            if requested is None or "shuffled" in requested:
                plans["shuffled"] = shuffled
            if requested is None or "length_matched" in requested:
                # Legacy callers do not supply a bank; use the same deterministic
                # non-true control for length matching rather than inventing one.
                plans["length_matched"] = list(shuffled)
        elif requested is None:
            raise ValueError("plan_bank or shuffled_future is required for shuffled controls")
        else:
            raise ValueError(
                "plan_bank is required for shuffled/length_matched controls"
            )

    if requested is None or bool(requested & set(PERTURBATION_VARIANTS)):
        replacement_pool: List[str] = []
        if plan_bank is not None:
            sample_run = sample.get("run_id")
            for candidate in plan_bank:
                if candidate == sample:
                    continue
                if sample_run is not None and candidate.get("run_id") == sample_run:
                    continue
                for action in _to_list(candidate.get("future_actions")):
                    text = str(action)
                    if text not in replacement_pool:
                        replacement_pool.append(text)
        plans.update(
            _perturbation_plans(
                future,
                noop_text=str(noop_text),
                nested=nested_perturbations,
                replacement_pool=replacement_pool,
                perturbation_replacement=perturbation_replacement,
                tokenizer=tokenizer,
                seed=seed,
            )
        )
    if requested is not None:
        missing = requested - set(plans)
        # perturb_1/perturb_2 are intentionally unavailable for single-step plans.
        fatal = missing - set(PERTURBATION_VARIANTS)
        if fatal:
            raise ValueError(f"unsupported plan controls requested: {sorted(fatal)}")
    return plans
