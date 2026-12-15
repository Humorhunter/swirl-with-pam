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

from evaluation.trajectory.metrics import image_metrics, strip_special, token_metrics
from grpo.grpo_trainer import LiquidImageTokenLogitsProcessor
from grpo_idp.grpo_trainer import LiquidTextTokenLogitsProcessor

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
    return parser.parse_args()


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
    model.resize_token_embeddings(len(tokenizer))

    special_ids = {
        tokenizer.pad_token_id,
        tokenizer.eos_token_id,
        tokenizer.bos_token_id,
    }
    eoi_id = tokenizer.encode("<eoi>", add_special_tokens=False)[-1]
    special_ids.add(eoi_id)

    if args.task == "fdm":
        processors = LogitsProcessorList([
            LiquidImageTokenLogitsProcessor(
                start_idx=args.image_start_idx,
                token_count=args.image_token_count,
            )
        ])
        max_new_tokens = args.gen_len * args.image_token_length
        min_new_tokens = max_new_tokens
    else:
        processors = LogitsProcessorList([
            LiquidTextTokenLogitsProcessor(image_start_idx=args.image_start_idx)
        ])
        max_new_tokens = args.max_new_tokens
        min_new_tokens = 0

    ds = load_from_disk(args.data_path)
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    records: List[Dict[str, object]] = []
    for idx, sample in enumerate(ds):
        prompt_key = PROMPT_KEYS[args.task]
        prompt_ids = sample.get(prompt_key)
        if not prompt_ids:
            continue
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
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
        "model_path": args.model_path,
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
