"""PAM -> FDM trajectory rollout helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from transformers import LogitsProcessorList

from data.trajectory_prompts import (
    build_fdm_prompt,
    build_pam_prompt,
    eoi_id_from_tokenizer,
    split_frame_tokens,
)
from grpo.logits import FrameEoiLogitsProcessor
from grpo_idp.grpo_trainer import LiquidTextTokenLogitsProcessor


def _decode(ids: Sequence[int], tokenizer) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=True).strip()


def _sequence_tensor(output):
    return output.sequences if hasattr(output, "sequences") else output


def generate_actions(
    model,
    tokenizer,
    past_actions: Sequence[str],
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> List[str]:
    """Generate a future action plan with PAM."""
    prompt = build_pam_prompt(tokenizer, past_actions).unsqueeze(0).to(device)
    processor = LogitsProcessorList([
        LiquidTextTokenLogitsProcessor(image_start_idx=256000)
    ])
    do_sample = temperature > 0
    kwargs = {
        "input_ids": prompt,
        "attention_mask": torch.ones_like(prompt),
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "logits_processor": processor,
    }
    if do_sample:
        kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if top_k is not None:
            kwargs["top_k"] = top_k
    with torch.no_grad():
        output = model.generate(**kwargs)
    sequences = _sequence_tensor(output)
    completion = sequences[0, prompt.shape[1] :]
    return [_decode(completion.tolist(), tokenizer)]


def generate_frames(
    model,
    tokenizer,
    prompt: torch.Tensor,
    gen_len: int,
    device: torch.device,
    frame_token_length: int = 1024,
    image_start_idx: int = 256000,
    image_token_count: int = 8192,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> List[List[int]]:
    """Generate exactly ``gen_len`` frames, each 1024 VQ tokens + <eoi>."""
    if gen_len < 1:
        raise ValueError("gen_len must be >= 1")
    eoi_id = eoi_id_from_tokenizer(tokenizer)
    prompt = prompt.unsqueeze(0).to(device)
    processor = LogitsProcessorList([
        FrameEoiLogitsProcessor(
            prompt_length=prompt.shape[1],
            eoi_id=eoi_id,
            start_idx=image_start_idx,
            token_count=image_token_count,
            frame_token_length=frame_token_length,
        )
    ])
    max_new_tokens = gen_len * (frame_token_length + 1)
    do_sample = temperature > 0
    kwargs = {
        "input_ids": prompt,
        "attention_mask": torch.ones_like(prompt),
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "logits_processor": processor,
        "use_cache": True,
    }
    if do_sample:
        kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if top_k is not None:
            kwargs["top_k"] = top_k
    with torch.no_grad():
        output = model.generate(**kwargs)
    sequences = _sequence_tensor(output)
    completion = sequences[0, prompt.shape[1] :].tolist()
    frames = split_frame_tokens(completion, frame_token_length, eoi_id)
    if len(frames) != gen_len:
        raise RuntimeError(
            f"FDM generated {len(frames)} frames, expected {gen_len}"
        )
    return frames


def rollout_trajectory(
    pam_model,
    fdm_model,
    tokenizer,
    past_vq_tokens: Sequence[Sequence[int]],
    past_actions: Sequence[str],
    gen_len: int,
    device: torch.device,
    mode: str = "pam",
    teacher_forced_actions: Optional[Sequence[str]] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    frame_token_length: int = 1024,
    image_start_idx: int = 256000,
    image_token_count: int = 8192,
) -> Dict[str, object]:
    """Run PAM (or teacher-forced actions) followed by FDM."""
    if mode == "pam":
        actions = generate_actions(
            pam_model,
            tokenizer,
            past_actions,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        action_plan = [actions[0]]
    elif mode == "teacher_forced":
        if teacher_forced_actions is None:
            raise ValueError("teacher_forced mode needs teacher_forced_actions")
        action_plan = list(teacher_forced_actions)
    else:
        raise ValueError(f"Unknown rollout mode: {mode}")

    past_vq = [torch.tensor(tokens, dtype=torch.long) for tokens in past_vq_tokens]
    prompt = build_fdm_prompt(tokenizer, past_vq, list(past_actions), action_plan)
    if prompt is None:
        raise RuntimeError("Could not build FDM prompt from past frames/actions")

    frames = generate_frames(
        fdm_model,
        tokenizer,
        prompt,
        gen_len=gen_len,
        device=device,
        frame_token_length=frame_token_length,
        image_start_idx=image_start_idx,
        image_token_count=image_token_count,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    return {
        "mode": mode,
        "past_actions": list(past_actions),
        "generated_action_plan": action_plan,
        "generated_frames": frames,
        "num_generated_frames": len(frames),
    }
