#!/usr/bin/env python3
"""Evaluate a trajectory model on a held-out tokenized split.

This script is intentionally read-only with respect to training data: point
``--data_path`` at ``id_test``/``ood_test`` and it writes metrics to JSON.
FDM generation is constrained to the image vocabulary; IDM/PAM are text
policies.  No CLIP/VQ decoder is required for the token-level metrics here.
"""

from __future__ import annotations

import argparse
import json
import sys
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

from data.trajectory_prompts import split_frame_tokens
from evaluation.trajectory.metrics import image_metrics, strip_special, token_metrics
from evaluation.trajectory.vision_metrics import evaluate_decoded_frames
from grpo.logits import FrameEoiLogitsProcessor
from grpo_idp.grpo_trainer import LiquidTextTokenLogitsProcessor
from inference.trajectory_rollout import rollout_trajectory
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
        choices=["teacher_forced", "pam_rollout"],
        default="teacher_forced",
        help="pam_rollout uses PAM-generated action plans followed by FDM",
    )
    parser.add_argument(
        "--pam_model_path",
        default=None,
        help="PAM checkpoint required for --mode pam_rollout",
    )
    parser.add_argument("--vq_vae_config_path", default=None)
    parser.add_argument("--vq_vae_checkpoint_path", default=None)
    return parser.parse_args()


def _add_decoded_metrics(metrics, decoder, predicted_frames, target_frames, device):
    if decoder is None or not predicted_frames or not target_frames:
        return
    predicted_tensor = torch.tensor(predicted_frames, dtype=torch.long, device=device)
    target_tensor = torch.tensor(target_frames, dtype=torch.long, device=device)
    predicted_images = decoder.decode(predicted_tensor)
    target_images = decoder.decode(target_tensor)
    metrics.update(evaluate_decoded_frames(predicted_images, target_images))


def main():
    args = parse_args()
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

    if args.task == "fdm":
        processors = None
        max_new_tokens = args.gen_len * (args.image_token_length + 1)
        min_new_tokens = max_new_tokens
    else:
        processors = LogitsProcessorList([
            LiquidTextTokenLogitsProcessor(image_start_idx=args.image_start_idx)
        ])
        max_new_tokens = args.max_new_tokens
        min_new_tokens = 0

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

    if args.mode == "pam_rollout":
        if args.task != "fdm":
            raise ValueError("--mode pam_rollout requires --task fdm")
        if not args.pam_model_path:
            raise ValueError("--mode pam_rollout requires --pam_model_path")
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

    records: List[Dict[str, object]] = []
    for idx, sample in enumerate(ds):
        if args.mode == "pam_rollout":
            num_past = int(sample.get("num_past_frames", 1))
            past_vq = [list(frame) for frame in sample["frame_image_ids"][:num_past]]
            past_actions = list(sample.get("past_actions", []))
            rollout = rollout_trajectory(
                pam_model=pam_model,
                fdm_model=model,
                tokenizer=tokenizer,
                past_vq_tokens=past_vq,
                past_actions=past_actions,
                gen_len=args.gen_len,
                device=device,
                mode="pam",
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                frame_token_length=args.image_token_length,
                image_start_idx=args.image_start_idx,
                image_token_count=args.image_token_count,
            )
            target = strip_special(sample.get("future_image_ids", []), special_ids)
            predicted = [token for frame in rollout["generated_frames"] for token in frame]
            metrics = image_metrics(predicted, target)
            action_target = strip_special(
                sample.get("future_action_ids", sample.get("action_ids", [])),
                special_ids,
            )
            action_predicted = tokenizer.encode(
                rollout["generated_action_plan"][0], add_special_tokens=False
            )
            metrics.update(token_metrics(action_predicted, action_target))
            metrics["generated_action_plan"] = rollout["generated_action_plan"]
            target_frames = split_frame_tokens(
                sample.get("future_image_ids", []),
                args.image_token_length,
                eoi_id,
            )
            _add_decoded_metrics(
                metrics, decoder, rollout["generated_frames"], target_frames, device
            )
            records.append(metrics)
            if (idx + 1) % 20 == 0:
                print(f"[eval] {idx + 1}/{len(ds)}")
            continue

        prompt_key = PROMPT_KEYS[args.task]
        prompt_ids = sample.get(prompt_key)
        if not prompt_ids:
            continue
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        if args.task == "fdm":
            processors = LogitsProcessorList([
                FrameEoiLogitsProcessor(
                    prompt_length=prompt.shape[1],
                    eoi_id=eoi_id,
                    start_idx=args.image_start_idx,
                    token_count=args.image_token_count,
                    frame_token_length=args.image_token_length,
                )
            ])
        with torch.no_grad():
            output = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                logits_processor=processors,
                use_cache=True,
            )
        completion = output[0, prompt.shape[1]:].tolist()

        if args.task == "fdm":
            target = strip_special(sample.get("future_image_ids", []), special_ids)
            predicted = strip_special(completion, special_ids)
            metrics = image_metrics(predicted, target)
            predicted_frames = split_frame_tokens(
                completion, args.image_token_length, eoi_id
            )
            target_frames = split_frame_tokens(
                sample.get("future_image_ids", []),
                args.image_token_length,
                eoi_id,
            )
            _add_decoded_metrics(
                metrics, decoder, predicted_frames, target_frames, device
            )
        else:
            target = strip_special(
                sample.get("future_action_ids", sample.get("action_ids", [])),
                special_ids,
            )
            predicted = strip_special(completion, special_ids)
            metrics = token_metrics(predicted, target)

        records.append(metrics)
        if (idx + 1) % 20 == 0:
            print(f"[eval] {idx + 1}/{len(ds)}")

    if not records:
        raise RuntimeError(f"no evaluable samples in {args.data_path}")

    summary: Dict[str, object] = {
        "task": args.task,
        "mode": args.mode,
        "model_path": args.model_path,
        "pam_model_path": args.pam_model_path,
        "data_path": args.data_path,
        "num_samples": len(records),
    }
    for key in records[0]:
        vals = [r[key] for r in records if r.get(key) is not None]
        if vals and all(isinstance(v, (int, float)) for v in vals):
            summary[f"mean_{key}"] = mean(vals)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
