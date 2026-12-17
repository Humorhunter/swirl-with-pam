from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo.checkpoints import resolve_standalone_checkpoints


def test_standalone_checkpoints_resolve_explicit_paths():
    reward, ref = resolve_standalone_checkpoints("/policy", "/reward", "/ref")
    assert reward == "/reward"
    assert ref == "/ref"


def test_standalone_ref_defaults_to_policy():
    reward, ref = resolve_standalone_checkpoints("/policy", "/reward", None)
    assert reward == "/reward"
    assert ref == "/policy"


def test_standalone_self_reward_requires_opt_in():
    try:
        resolve_standalone_checkpoints("/policy", None, None)
    except ValueError as exc:
        assert "reward_model_path" in str(exc)
    else:
        raise AssertionError("expected ValueError")

    reward, ref = resolve_standalone_checkpoints(
        "/policy", None, None, allow_self_reward=True
    )
    assert reward == "/policy"
    assert ref == "/policy"
