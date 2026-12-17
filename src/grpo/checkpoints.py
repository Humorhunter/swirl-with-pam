"""Checkpoint resolution for standalone GRPO entry points."""

from __future__ import annotations

from typing import Optional, Tuple


def resolve_standalone_checkpoints(
    policy_path: str,
    reward_model_path: Optional[str],
    ref_model_path: Optional[str],
    allow_self_reward: bool = False,
) -> Tuple[str, str]:
    """Return ``(reward_model_path, ref_model_path)``.

    A trajectory policy must not silently score itself with the same model.
    Callers that really want the legacy behavior must opt in explicitly.
    """
    if not policy_path:
        raise ValueError("policy_path is required")
    if not reward_model_path:
        if not allow_self_reward:
            raise ValueError(
                "reward_model_path is required; pass allow_self_reward=True only "
                "for non-trajectory legacy runs"
            )
        reward_model_path = policy_path
    return reward_model_path, ref_model_path or policy_path
