#!/usr/bin/env python3
"""Evaluate a trajectory model on a held-out tokenized split.

This script is intentionally read-only with respect to training data: point
``--data_path`` at ``id_test``/``ood_test`` and it writes metrics to JSON.
FDM generation is constrained to the image vocabulary; IDM/PAM are text
policies.  No CLIP/VQ decoder is required for the token-level metrics here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from data.trajectory_prompts import build_fdm_prompt, split_frame_tokens
from evaluation.trajectory.metrics import image_metrics, strip_special, token_metrics
from evaluation.trajectory.plan_controls import (
    PLAN_VARIANTS,
    SCORED_PLAN_VARIANTS,
    make_variant_plans,
    plan_text,
)
from evaluation.trajectory.vision_metrics import evaluate_decoded_frames
from grpo.logits import FrameEoiLogitsProcessor
from grpo_idp.grpo_trainer import LiquidTextTokenLogitsProcessor
from inference.trajectory_rollout import (
    generate_actions,
    generate_frames,
    rollout_trajectory,
)
from experiment_pipeline.common import json_safe
from experiment_pipeline.tracking import tracker_from_env
from utils import ensure_token_embeddings

PROMPT_KEYS = {
    "fdm": "fdp_prompt_ids",
    "idm": "idp_prompt_ids",
    "pam": "pam_prompt_ids",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--task", required=True, choices=sorted(PROMPT_KEYS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--gen_len", type=int, default=2)
    parser.add_argument("--image_token_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--image_start_idx", type=int, default=256000)
    parser.add_argument("--image_token_count", type=int, default=8192)
    parser.add_argument(
        "--mode",
        choices=[
            "teacher_forced",
            "pam_rollout",
            "plan_ranking",
            "action_eval",
            "fdm_rollout",
        ],
        default="teacher_forced",
        help=(
            "Explicit modes: plan_ranking, action_eval, fdm_rollout. "
            "teacher_forced and pam_rollout remain compatibility aliases."
        ),
    )
    parser.add_argument(
        "--plan_mode",
        choices=["true", "pam", *[v for v in PLAN_VARIANTS if v != "true"]],
        default=None,
        help="Plan source for fdm_rollout (compatibility aliases use plan_variant)",
    )
    parser.add_argument(
        "--pam_model_path",
        default=None,
        help="PAM checkpoint required for --mode pam_rollout",
    )
    parser.add_argument("--vq_vae_config_path", default=None)
    parser.add_argument("--vq_vae_checkpoint_path", default=None)
    default_motion_mask = REPO_ROOT / "configs" / "domino_action_free" / "motion_mask_v1.json"
    parser.add_argument(
        "--motion_mask_config",
        default=str(default_motion_mask) if default_motion_mask.exists() else None,
    )
    parser.add_argument("--lpips_checkpoint", default=None)
    parser.add_argument("--require_lpips", action="store_true")
    parser.add_argument(
        "--plan_variant",
        choices=list(PLAN_VARIANTS),
        default="true",
        help="Shared plan control for FDM teacher-forced/plan-control evaluation",
    )
    parser.add_argument(
        "--plan_bank_path",
        default=None,
        help="Optional HF dataset supplying other-run plans for shuffled/length_matched controls",
    )
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top_p", type=float, default=0.96)
    parser.add_argument("--top_k", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--generation_seeds",
        default="42,43,44,45",
        help="Comma-separated base generation seeds; per-transition deterministic mapping",
    )
    parser.add_argument("--enable_tracking", action="store_true")
    parser.add_argument("--tracking_project", default="swirl-trajectory-eval")
    parser.add_argument("--run_name", default=None)
    return parser.parse_args()


def _decode_frames(decoder, frames, device, image_start_idx):
    images = []
    for frame in frames:
        try:
            tensor = torch.tensor([frame], dtype=torch.long, device=device)
            # Dataset/cached VQ ids use Chameleon's global vocabulary offset;
            # the local VQ decoder expects raw codebook indices.
            tensor = tensor - int(image_start_idx)
            decoded = decoder.decode(tensor)
            images.append(decoded[0] if isinstance(decoded, list) else decoded)
        except Exception:
            images.append(None)
    return images


def _add_decoded_metrics(
    metrics,
    decoder,
    predicted_frames,
    target_frames,
    device,
    *,
    image_start_idx: int = 256000,
    prefix: str = "",
    source_frames=None,
    motion_cfg=None,
    lpips_model=None,
):
    if decoder is None or not predicted_frames or not target_frames:
        return
    predicted_images = _decode_frames(
        decoder, predicted_frames, device, image_start_idx
    )
    target_images = _decode_frames(decoder, target_frames, device, image_start_idx)
    source_images = None
    if source_frames is not None and len(source_frames) >= len(target_frames):
        source_images = _decode_frames(
            decoder, source_frames[: len(target_frames)], device, image_start_idx
        )
    decoded = evaluate_decoded_frames(
        predicted_images,
        target_images,
        source_images=source_images,
        motion_cfg=motion_cfg,
        lpips_model=lpips_model,
    )
    total_frames = len(predicted_images)
    successful_frames = sum(image is not None for image in predicted_images)
    metrics[f"{prefix}decode_total_frames"] = total_frames
    metrics[f"{prefix}decode_failed_frames"] = total_frames - successful_frames
    metrics[f"{prefix}valid_image_rate"] = (
        successful_frames / total_frames if total_frames else None
    )
    if total_frames and successful_frames < total_frames:
        metrics[f"{prefix}blank_corrupt_rate"] = 1.0
    for key, value in decoded.items():
        metrics[f"{prefix}{key}"] = value


def _load_motion_config(path):
    if not path:
        return None
    import json as _json

    with open(path, encoding="utf-8") as handle:
        cfg = _json.load(handle)
    if cfg.get("threshold") is None:
        raise ValueError(f"motion mask config has no frozen threshold: {path}")
    return cfg


def _load_lpips(required: bool, checkpoint=None):
    canonical_name = "alexnet-owt-7be5be79.pth"
    if checkpoint:
        checkpoint_path = Path(checkpoint).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"LPIPS checkpoint not found: {checkpoint}")
        if checkpoint_path.name != canonical_name:
            raise ValueError(
                f"LPIPS checkpoint must be named {canonical_name}, "
                f"got {checkpoint_path.name}"
            )
        if checkpoint_path.parent.name != "checkpoints":
            raise ValueError(
                "LPIPS checkpoint must live under a torch hub checkpoints directory: "
                f"{checkpoint_path}"
            )
        checkpoint_path = checkpoint_path.resolve()
        hub_weight = checkpoint_path
        torch.hub.set_dir(str(checkpoint_path.parent.parent))
    else:
        hub_weight = (
            Path(torch.hub.get_dir())
            / "checkpoints"
            / canonical_name
        )
    if not hub_weight.is_file():
        if required:
            raise FileNotFoundError(
                "LPIPS requires local torchvision AlexNet weights at "
                f"{hub_weight}"
            )
        return None
    try:
        import lpips
    except ImportError as exc:
        if required:
            raise RuntimeError(
                "LPIPS requested but the lpips package is not installed"
            ) from exc
        return None
    try:
        return lpips.LPIPS(net="alex", spatial=True).eval()
    except Exception as exc:  # pragma: no cover - provisioning dependent
        if required:
            raise RuntimeError(f"failed to load LPIPS: {exc}") from exc
        return None


def _source_frames_for_future(sample, target_frames):
    num_past = int(sample.get("num_past_frames", 0))
    frames = sample.get("frame_image_ids", [])
    if num_past < 1 or len(frames) < num_past or not target_frames:
        return None
    return [list(frames[num_past - 1])] + [
        list(frame) for frame in target_frames[:-1]
    ]


def _generation_seed(base_seed: int, transition_id) -> int:
    digest = hashlib.sha256(str(transition_id).encode("utf-8")).hexdigest()[:8]
    return int((int(base_seed) + int(digest, 16)) % (2 ** 32))


def _seed_generation(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _plan_bank_from_dataset(dataset):
    bank = []
    for sample in dataset:
        bank.append(
            {
                "transition_id": sample.get("transition_id"),
                "run_id": sample.get("run_id"),
                "future_actions": list(sample.get("future_actions", [])),
            }
        )
    return bank


def _build_plan_prompt(sample, plan, tokenizer, device):
    num_past = int(sample.get("num_past_frames", 0))
    frames = sample.get("frame_image_ids", [])
    if num_past < 1 or len(frames) < num_past:
        raise ValueError(
            f"sample {sample.get('transition_id')!r} lacks past VQ frames for plan control"
        )
    past_vq = [
        torch.tensor([int(x) for x in frame], dtype=torch.long)
        for frame in frames[:num_past]
    ]
    prompt = build_fdm_prompt(
        tokenizer,
        past_vq,
        list(sample.get("past_actions", [])),
        list(plan),
    )
    if prompt is None:
        raise ValueError(
            f"could not build FDM prompt for sample {sample.get('transition_id')!r}"
        )
    return prompt.to(device)


def _metadata(sample, elapsed: float) -> Dict[str, object]:
    return {
        "transition_id": sample.get("transition_id"),
        "run_id": sample.get("run_id"),
        "split": sample.get("split"),
        "eval_seconds": float(elapsed),
    }


def _last_past_frame(sample, image_token_length: int, gen_len: int):
    num_past = int(sample.get("num_past_frames", 0))
    frames = sample.get("frame_image_ids", [])
    if num_past < 1 or len(frames) < num_past:
        return None
    last = [int(x) for x in frames[num_past - 1]][:image_token_length]
    if not last:
        return None
    return last * max(1, gen_len)


def _copy_baselines(
    sample,
    tokenizer,
    *,
    task: str,
    image_token_length: int,
    gen_len: int,
    special_ids,
):
    metrics: Dict[str, object] = {}
    if task == "fdm":
        copy_frames = _last_past_frame(sample, image_token_length, gen_len)
        target = strip_special(sample.get("future_image_ids", []), special_ids)
        if copy_frames is not None:
            metrics["vq_copy_predicted_len"] = len(copy_frames)
            metrics.update(
                {
                    f"vq_copy_{k}": v
                    for k, v in image_metrics(copy_frames, target).items()
                }
            )
    action_target = strip_special(
        sample.get("future_action_ids", sample.get("action_ids", [])),
        special_ids,
    )
    past_actions = list(sample.get("past_actions", []))
    if past_actions:
        last_ids = tokenizer.encode(
            str(past_actions[-1]), add_special_tokens=False
        )
        copy_action = list(last_ids) * max(1, len(sample.get("future_action_segments", [])) or gen_len)
        metrics["action_copy_predicted_len"] = len(copy_action)
        metrics.update(
            {
                f"action_copy_{k}": v
                for k, v in token_metrics(copy_action, action_target).items()
            }
        )
    return metrics


def _add_deltas(metrics: Dict[str, object], baseline: str):
    for metric_name in (
        "image_token_accuracy",
        "image_token_mse",
        "token_accuracy",
        "exact_match",
        "ssim",
        "pixel_mse",
    ):
        candidate = metrics.get(metric_name)
        baseline_value = metrics.get(f"{baseline}_{metric_name}")
        if isinstance(candidate, (int, float)) and isinstance(
            baseline_value, (int, float)
        ):
            metrics[f"delta_{metric_name}_vs_{baseline}"] = float(
                candidate
            ) - float(baseline_value)




def _as_int_list(value):
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(x) for x in value]


def _parse_generation_seeds(value):
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    else:
        parts = [str(part).strip() for part in value]
    seeds = [int(part) for part in parts]
    if not seeds:
        raise ValueError("at least one generation seed is required")
    return seeds


def _record_identity(sample, args, *, generation_seed=None, torch_seed=None, plan_mode=None):
    return {
        "mode": args.mode,
        "task": args.task,
        "model_path": args.model_path,
        "pam_model_path": args.pam_model_path,
        "window_start": sample.get("window_start"),
        "horizon": sample.get("num_future_frames"),
        "plan_mode": plan_mode,
        "plan_variant": plan_mode,
        "generation_seed": generation_seed,
        "torch_seed": torch_seed,
    }


def _score_sequence_nll(model, prompt_ids, target_ids, device):
    prompt = _as_int_list(prompt_ids)
    target = _as_int_list(target_ids)
    if not prompt or not target:
        raise ValueError("prompt and target must both be non-empty for NLL scoring")
    input_ids = torch.tensor([prompt + target], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
    shifted_logits = logits[0, len(prompt) - 1 : -1].float()
    shifted_labels = torch.tensor(target, dtype=torch.long, device=device)
    loss = torch.nn.functional.cross_entropy(
        shifted_logits, shifted_labels, reduction="mean"
    )
    predictions = shifted_logits.argmax(dim=-1)
    accuracy = (predictions == shifted_labels).float().mean()
    return float(loss.item()), float(accuracy.item())


def _plan_target_ids(tokenizer, actions, eos_id):
    ids = tokenizer.encode(plan_text(actions), add_special_tokens=False)
    if not ids or int(ids[-1]) != int(eos_id):
        ids = list(ids) + [int(eos_id)]
    return _as_int_list(ids)


def _evaluate_plan_ranking_sample(
    sample,
    model,
    tokenizer,
    device,
    plan_bank,
    args,
    eos_id,
    sample_start,
):
    prompt_ids = _as_int_list(sample.get("pam_prompt_ids"))
    if not prompt_ids:
        return None
    plans = make_variant_plans(
        sample,
        plan_bank=plan_bank,
        noop_text="no change",
        seed=args.seed,
        tokenizer=tokenizer,
    )
    scored_variants = [v for v in SCORED_PLAN_VARIANTS if v in plans]
    if "true" not in scored_variants:
        raise ValueError("plan ranking requires the true plan")
    metrics = {}
    nlls = {}
    for variant in scored_variants:
        target_ids = _plan_target_ids(tokenizer, plans[variant], eos_id)
        nll, accuracy = _score_sequence_nll(model, prompt_ids, target_ids, device)
        metrics[f"{variant}_nll"] = nll
        metrics[f"{variant}_nll_token_accuracy"] = accuracy
        metrics[f"{variant}_target_tokens"] = float(len(target_ids))
        nlls[variant] = nll
    true_nll = nlls["true"]
    baselines = [variant for variant in scored_variants if variant != "true"]
    if baselines:
        metrics["ranking_accuracy"] = float(
            sum(true_nll < nlls[variant] for variant in baselines) / len(baselines)
        )
        metrics["plan_rank"] = float(
            1 + sum(nlls[variant] < true_nll for variant in baselines)
        )
        metrics["true_is_best"] = float(
            all(true_nll < nlls[variant] for variant in baselines)
        )
        for variant in baselines:
            metrics[f"nll_delta_true_minus_{variant}"] = true_nll - nlls[variant]
            metrics[f"nll_improvement_{variant}_minus_true"] = (
                nlls[variant] - true_nll
            )
    metrics["num_scored_plans"] = float(len(scored_variants))
    metrics["plan_ranking_no_plan_scored"] = 0.0
    metrics["plan_ranking_no_plan_excluded"] = 1.0
    metrics["plan_bank_size"] = float(len(plan_bank)) if plan_bank else 0.0
    metrics["plan_true_nonempty"] = float(bool(plans["true"]))
    metrics["plan_true_empty"] = float(not bool(plans["true"]))
    metrics["plan_no_plan_empty"] = float(not plans.get("no_plan", []))
    metrics.update(_metadata(sample, time.perf_counter() - sample_start))
    metrics.update(_record_identity(sample, args, plan_mode="all"))
    return metrics


def _token_edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            cost = 0 if left_item == right_item else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        previous = current
    return previous[-1]


def _parse_action_format(text):
    if not isinstance(text, str) or not text.strip():
        return []
    if any(tag in text for tag in ("<boi>", "<eoi>", "<image>", "<eos>", "<pad>")):
        return None
    if len(text) > 4096:
        return None
    if any(ord(char) < 32 and char not in "\n\r\t" for char in text):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1:
        parts = [part.strip() for part in re.split(r" {2,}", lines[0]) if part.strip()]
    else:
        parts = lines
    return parts


def _normalize_text(text):
    return " ".join(str(text).split())


def _pairwise_normalized_edit_distance(sequences):
    values = []
    for index, left in enumerate(sequences):
        for right in sequences[index + 1 :]:
            values.append(
                _token_edit_distance(left, right)
                / max(len(left), len(right), 1)
            )
    return float(sum(values) / len(values)) if values else 0.0


def _evaluate_action_sample(
    sample,
    model,
    tokenizer,
    device,
    args,
    special_ids,
    eos_id,
    generation_seeds,
    sample_start,
):
    prompt_ids = _as_int_list(sample.get(PROMPT_KEYS[args.task]))
    if not prompt_ids:
        return []
    raw_target = sample.get("future_action_ids")
    if raw_target is None:
        raw_target = sample.get("action_ids", [])
    target_ids = strip_special(_as_int_list(raw_target), special_ids)
    target_for_nll = list(target_ids)
    if not target_for_nll or int(target_for_nll[-1]) != int(eos_id):
        target_for_nll.append(int(eos_id))
    teacher_nll, teacher_accuracy = _score_sequence_nll(
        model, prompt_ids, target_for_nll, device
    )
    future_actions = list(sample.get("future_actions", []))
    target_text = plan_text(future_actions)
    baselines = _copy_baselines(
        sample,
        tokenizer,
        task=args.task,
        image_token_length=args.image_token_length,
        gen_len=args.gen_len,
        special_ids=special_ids,
    )
    records = []
    generated_sequences = []
    generated_texts = []
    for base_seed in generation_seeds:
        actual_seed = _generation_seed(base_seed, sample.get("transition_id", ""))
        _seed_generation(actual_seed)
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        processors = LogitsProcessorList([
            LiquidTextTokenLogitsProcessor(image_start_idx=args.image_start_idx)
        ])
        generation_kwargs = {
            "input_ids": prompt,
            "attention_mask": torch.ones_like(prompt),
            "max_new_tokens": args.max_new_tokens,
            "min_new_tokens": 0,
            "do_sample": args.temperature > 0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "logits_processor": processors,
            "use_cache": True,
        }
        if args.temperature > 0:
            generation_kwargs["temperature"] = args.temperature
            if args.top_p is not None:
                generation_kwargs["top_p"] = args.top_p
            if args.top_k is not None:
                generation_kwargs["top_k"] = args.top_k
        with torch.no_grad():
            output = model.generate(**generation_kwargs)
        sequences = output.sequences if hasattr(output, "sequences") else output
        completion = sequences[0, prompt.shape[1] :].tolist()
        generated_text = tokenizer.decode(
            completion, skip_special_tokens=True
        ).strip()
        predicted_ids = strip_special(completion, special_ids)
        metrics = token_metrics(predicted_ids, target_ids)
        metrics.update(baselines)
        _add_deltas(metrics, "action_copy")
        metrics["teacher_nll"] = teacher_nll
        metrics["teacher_token_accuracy"] = teacher_accuracy
        metrics["generated_plan"] = generated_text
        metrics["empty_plan_rate"] = float(not generated_text)
        parsed = _parse_action_format(generated_text)
        metrics["action_format_valid"] = float(parsed is not None and bool(parsed))
        metrics["action_invalid_format_rate"] = float(
            parsed is None or not parsed
        )
        metrics["action_count_match"] = float(
            parsed is not None and len(parsed) == len(future_actions)
        )
        metrics["num_generated_actions"] = float(len(parsed) if parsed is not None else 0)
        metrics["action_normalized_exact_match"] = float(
            _normalize_text(generated_text) == _normalize_text(target_text)
        )
        distance = _token_edit_distance(predicted_ids, target_ids)
        metrics["action_token_edit_distance"] = float(distance)
        metrics["action_normalized_edit_distance"] = float(
            distance / max(len(predicted_ids), len(target_ids), 1)
        )
        metrics["generation_seed"] = float(base_seed)
        metrics["torch_seed"] = float(actual_seed)
        metrics["generation_temperature"] = float(args.temperature)
        metrics.update(_metadata(sample, time.perf_counter() - sample_start))
        metrics.update(
            _record_identity(
                sample,
                args,
                generation_seed=base_seed,
                torch_seed=actual_seed,
                plan_mode="generated",
            )
        )
        records.append(metrics)
        generated_sequences.append(predicted_ids)
        generated_texts.append(generated_text)
    pairwise = _pairwise_normalized_edit_distance(generated_sequences)
    unique_rate = (
        len(set(generated_texts)) / len(generated_texts) if generated_texts else 0.0
    )
    for record in records:
        record["action_pairwise_normalized_edit_distance"] = pairwise
        record["action_unique_plan_rate"] = float(unique_rate)
    return records


def _evaluate_fdm_sample(
    sample,
    model,
    tokenizer,
    device,
    args,
    special_ids,
    eoi_id,
    plan_mode,
    plan_bank,
    pam_model,
    decoder,
    motion_cfg,
    lpips_model,
    generation_seeds,
    sample_start,
):
    fixed_prompt = None
    fixed_plan = None
    if plan_mode == "true":
        prompt_ids = _as_int_list(sample.get("fdp_prompt_ids"))
        if not prompt_ids:
            return []
        fixed_prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        fixed_plan = list(sample.get("future_actions", []))
    elif plan_mode != "pam":
        plans = make_variant_plans(
            sample,
            plan_bank=plan_bank,
            noop_text="no change",
            seed=args.seed,
            tokenizer=tokenizer,
            controls=[plan_mode],
        )
        if plan_mode not in plans:
            raise ValueError(
                f"plan mode {plan_mode!r} unavailable for sample "
                f"{sample.get('transition_id')!r}"
            )
        fixed_plan = list(plans[plan_mode])
        fixed_prompt = _build_plan_prompt(sample, fixed_plan, tokenizer, device)

    target_ids = strip_special(
        _as_int_list(sample.get("future_image_ids")), special_ids
    )
    target_frames = split_frame_tokens(
        sample.get("future_image_ids", []),
        args.image_token_length,
        eoi_id,
    )
    baselines = _copy_baselines(
        sample,
        tokenizer,
        task="fdm",
        image_token_length=args.image_token_length,
        gen_len=args.gen_len,
        special_ids=special_ids,
    )
    copy_frames = _last_past_frame(
        sample, args.image_token_length, args.gen_len
    )
    records = []
    for base_seed in generation_seeds:
        actual_seed = _generation_seed(base_seed, sample.get("transition_id", ""))
        _seed_generation(actual_seed)
        generated_plan = None
        action_plan = fixed_plan
        prompt = fixed_prompt
        if plan_mode == "pam":
            generated = generate_actions(
                pam_model,
                tokenizer,
                list(sample.get("past_actions", [])),
                device=device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
            generated_plan = generated[0] if generated else ""
            action_plan = [generated_plan]
            prompt = _build_plan_prompt(sample, action_plan, tokenizer, device)
        if prompt is None:
            raise ValueError(
                f"missing FDM prompt for sample {sample.get('transition_id')!r}"
            )
        frames = generate_frames(
            model,
            tokenizer,
            prompt,
            gen_len=args.gen_len,
            device=device,
            frame_token_length=args.image_token_length,
            image_start_idx=args.image_start_idx,
            image_token_count=args.image_token_count,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        predicted_ids = [token for frame in frames for token in frame]
        metrics = image_metrics(predicted_ids, target_ids)
        metrics.update(baselines)
        if action_plan is not None:
            metrics["plan_actions"] = list(action_plan)
            metrics["plan_text"] = plan_text(action_plan)
        metrics["plan_mode"] = plan_mode
        metrics["plan_variant"] = plan_mode
        if plan_mode == "pam":
            metrics["generated_action_plan"] = [generated_plan]
            metrics["pam_empty_plan"] = float(not str(generated_plan).strip())
        _add_decoded_metrics(
            metrics,
            decoder,
            frames,
            target_frames,
            device,
            image_start_idx=args.image_start_idx,
            source_frames=_source_frames_for_future(sample, target_frames),
            motion_cfg=motion_cfg,
            lpips_model=lpips_model,
        )
        if copy_frames is not None:
            _add_decoded_metrics(
                metrics,
                decoder,
                split_frame_tokens(copy_frames, args.image_token_length, None),
                target_frames,
                device,
                image_start_idx=args.image_start_idx,
                prefix="vq_copy_",
                source_frames=_source_frames_for_future(sample, target_frames),
                motion_cfg=motion_cfg,
                lpips_model=lpips_model,
            )
        _add_deltas(metrics, "vq_copy")
        _add_deltas(metrics, "action_copy")
        metrics["generation_seed"] = float(base_seed)
        metrics["torch_seed"] = float(actual_seed)
        metrics["generation_temperature"] = float(args.temperature)
        metrics["top_p"] = float(args.top_p) if args.top_p is not None else None
        metrics["top_k"] = float(args.top_k) if args.top_k is not None else None
        metrics.update(_metadata(sample, time.perf_counter() - sample_start))
        metrics.update(
            _record_identity(
                sample,
                args,
                generation_seed=base_seed,
                torch_seed=actual_seed,
                plan_mode=plan_mode,
            )
        )
        records.append(metrics)
    return records


def _run_main(args, tracker_box):
    requested_mode = args.mode
    effective_mode = requested_mode
    if args.mode == "pam_rollout":
        if args.task != "fdm":
            raise ValueError("--mode pam_rollout requires --task fdm")
        effective_mode = "fdm_rollout"
        plan_mode = "pam"
    elif args.mode == "teacher_forced":
        if args.task == "fdm":
            effective_mode = "fdm_rollout"
            plan_mode = args.plan_variant
        else:
            effective_mode = "action_eval"
            plan_mode = None
    elif args.mode == "fdm_rollout":
        if args.task != "fdm":
            raise ValueError("--mode fdm_rollout requires --task fdm")
        plan_mode = args.plan_mode or args.plan_variant or "true"
    elif args.mode == "action_eval":
        if args.task not in ("idm", "pam"):
            raise ValueError("--mode action_eval requires --task idm or pam")
        plan_mode = None
    elif args.mode == "plan_ranking":
        if args.task != "pam":
            raise ValueError("--mode plan_ranking requires --task pam")
        plan_mode = None
    else:
        raise ValueError(f"unsupported mode: {args.mode}")
    args.mode = effective_mode
    args.requested_mode = requested_mode
    generation_seeds = _parse_generation_seeds(args.generation_seeds)

    if args.plan_variant != "true" and effective_mode == "fdm_rollout":
        if args.plan_mode is None:
            plan_mode = args.plan_variant
    if args.plan_variant != "true" and effective_mode != "fdm_rollout":
        raise ValueError("--plan_variant controls apply only to FDM evaluation")
    if args.plan_variant != "true" and args.plan_mode is not None:
        if args.plan_mode != args.plan_variant:
            raise ValueError("--plan_mode and --plan_variant disagree")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        use_cache=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    ensure_token_embeddings(model, tokenizer)

    special_ids = {
        tokenizer.pad_token_id,
        tokenizer.eos_token_id,
        tokenizer.bos_token_id,
    }
    eoi_id = tokenizer.encode("<eoi>", add_special_tokens=False)[-1]
    special_ids.add(eoi_id)

    decoder = None
    if args.vq_vae_config_path or args.vq_vae_checkpoint_path:
        if not (args.vq_vae_config_path and args.vq_vae_checkpoint_path):
            raise ValueError("both VQ VAE config and checkpoint paths are required")
        from image_tokenizer import ChameleonImageTokenizer

        decoder = ChameleonImageTokenizer(
            cfg_path=args.vq_vae_config_path,
            ckpt_path=args.vq_vae_checkpoint_path,
            device=str(device),
        )
    motion_cfg = _load_motion_config(args.motion_mask_config)
    lpips_model = _load_lpips(args.require_lpips, args.lpips_checkpoint)
    if lpips_model is not None:
        lpips_model = lpips_model.to(device)

    pam_model = None
    if effective_mode == "fdm_rollout" and plan_mode == "pam":
        if not args.pam_model_path:
            raise ValueError("FDM plan_mode=pam requires --pam_model_path")
        pam_model = AutoModelForCausalLM.from_pretrained(
            args.pam_model_path,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            use_cache=False,
            low_cpu_mem_usage=True,
        ).to(device)
        pam_model.eval()
        if len(tokenizer) > pam_model.get_input_embeddings().num_embeddings:
            ensure_token_embeddings(pam_model, tokenizer)

    ds = load_from_disk(args.data_path)
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    plan_bank = None
    needs_plan_bank = effective_mode == "plan_ranking" or plan_mode in (
        "shuffled",
        "length_matched",
    )
    if needs_plan_bank:
        bank_ds = (
            load_from_disk(args.plan_bank_path)
            if args.plan_bank_path
            else ds
        )
        plan_bank = _plan_bank_from_dataset(bank_ds)

    tracker = None
    if args.enable_tracking:
        tracker = tracker_from_env(
            project=args.tracking_project,
            run_name=args.run_name or args.output.stem,
            log_dir=args.output.parent / "tracking",
            job_type="eval",
            tags=["eval", args.task, args.mode],
            config=json_safe(vars(args)),
        )
        tracker_box["tracker"] = tracker

    records: List[Dict[str, object]] = []
    for idx, sample in enumerate(ds):
        sample_start = time.perf_counter()
        if effective_mode == "plan_ranking":
            record = _evaluate_plan_ranking_sample(
                sample,
                model,
                tokenizer,
                device,
                plan_bank,
                args,
                tokenizer.eos_token_id,
                sample_start,
            )
            if record is not None:
                records.append(record)
        elif effective_mode == "action_eval":
            records.extend(
                _evaluate_action_sample(
                    sample,
                    model,
                    tokenizer,
                    device,
                    args,
                    special_ids,
                    tokenizer.eos_token_id,
                    generation_seeds,
                    sample_start,
                )
            )
        elif effective_mode == "fdm_rollout":
            records.extend(
                _evaluate_fdm_sample(
                    sample,
                    model,
                    tokenizer,
                    device,
                    args,
                    special_ids,
                    eoi_id,
                    plan_mode,
                    plan_bank,
                    pam_model,
                    decoder,
                    motion_cfg,
                    lpips_model,
                    generation_seeds,
                    sample_start,
                )
            )
        else:
            raise ValueError(f"unsupported effective mode: {effective_mode}")
        if (idx + 1) % 20 == 0:
            print(f"[eval] {idx + 1}/{len(ds)}")

    if not records:
        raise RuntimeError(f"no evaluable samples in {args.data_path}")

    summary: Dict[str, object] = {
        "task": args.task,
        "mode": args.mode,
        "requested_mode": args.requested_mode,
        "plan_mode": plan_mode,
        "model_path": args.model_path,
        "pam_model_path": args.pam_model_path,
        "data_path": args.data_path,
        "num_samples": len(records),
        "generation_seeds": list(generation_seeds),
        "generation_temperature": float(args.temperature),
        "top_p": float(args.top_p) if args.top_p is not None else None,
        "top_k": int(args.top_k) if args.top_k is not None else None,
        "lpips_available": lpips_model is not None,
        "require_lpips": bool(args.require_lpips),
        "motion_mask_config": args.motion_mask_config,
        "vq_vae_config_path": args.vq_vae_config_path,
        "vq_vae_checkpoint_path": args.vq_vae_checkpoint_path,
    }
    generated_plans = [
        str(record["generated_plan"])
        for record in records
        if "generated_plan" in record
    ]
    if generated_plans:
        summary["generated_plan_unique_count"] = len(set(generated_plans))
        summary["generation_diversity_ratio"] = float(
            len(set(generated_plans)) / len(generated_plans)
        )
    all_keys = []
    for record in records:
        for key in record:
            if key not in all_keys:
                all_keys.append(key)
    for key in all_keys:
        vals = [r[key] for r in records if r.get(key) is not None]
        if vals and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals
        ):
            summary[f"mean_{key}"] = mean(vals)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output.with_name(args.output.stem + ".protocol.json")
    protocol = {
        key: summary.get(key)
        for key in (
            "task",
            "mode",
            "requested_mode",
            "plan_mode",
            "model_path",
            "pam_model_path",
            "data_path",
            "generation_seeds",
            "generation_temperature",
            "top_p",
            "top_k",
            "lpips_available",
            "require_lpips",
            "motion_mask_config",
            "vq_vae_config_path",
            "vq_vae_checkpoint_path",
        )
    }
    protocol["deterministic_seed_mapping"] = (
        "(generation_seed + int(sha256(transition_id)[:8], 16)) % 2**32"
    )
    summary["protocol_path"] = str(protocol_path)
    with open(protocol_path, "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
    payload = {"summary": summary, "records": records}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if tracker is not None:
        try:
            tracker.log(
                {f"eval/{key}": value for key, value in summary.items() if isinstance(value, (int, float)) and not isinstance(value, bool)},
                step=0,
            )
            tracker.finish("success")
        except Exception:
            pass
    print(json.dumps(summary, indent=2))


def main():
    args = parse_args()
    tracker_box = {}
    try:
        _run_main(args, tracker_box)
    except Exception as exc:
        tracker = tracker_box.get("tracker")
        if tracker is not None:
            tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
