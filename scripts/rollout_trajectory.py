#!/usr/bin/env python3
"""Run PAM -> FDM trajectory rollout on a JSON list of samples.

Input sample format::

    {
      "run_id": "...",
      "past_actions": ["...", "..."],
      "past_vq_tokens": [[...], [...], [...]],
      "future_actions": ["...", "..."]   # optional, for teacher_forced mode
    }

Example:
  python scripts/rollout_trajectory.py \
      --pam_model_path <pam> --fdm_model_path <fdm> --tokenizer_path <tokenizer> \
      --samples_json samples.json --output rollout.json --gen_len 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from inference.trajectory_rollout import rollout_trajectory
from utils import ensure_token_embeddings


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pam_model_path", required=True)
    parser.add_argument("--fdm_model_path", required=True)
    parser.add_argument("--tokenizer_path", required=True)
    parser.add_argument("--samples_json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["pam", "teacher_forced"], default="pam")
    parser.add_argument("--gen_len", type=int, default=2)
    parser.add_argument("--frame_token_length", type=int, default=1024)
    parser.add_argument("--image_start_idx", type=int, default=256000)
    parser.add_argument("--image_token_count", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def _load_model(path: str, device: torch.device):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        use_cache=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return model


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    pam_model = _load_model(args.pam_model_path, device)
    fdm_model = _load_model(args.fdm_model_path, device)
    if len(tokenizer) > pam_model.get_input_embeddings().num_embeddings:
        ensure_token_embeddings(pam_model, tokenizer)
    if len(tokenizer) > fdm_model.get_input_embeddings().num_embeddings:
        ensure_token_embeddings(fdm_model, tokenizer)

    with open(args.samples_json, encoding="utf-8") as f:
        samples = json.load(f)
    if not isinstance(samples, list):
        raise ValueError("samples_json must contain a JSON list")
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    records = []
    for index, sample in enumerate(samples):
        result = rollout_trajectory(
            pam_model,
            fdm_model,
            tokenizer,
            past_vq_tokens=sample["past_vq_tokens"],
            past_actions=sample["past_actions"],
            gen_len=args.gen_len,
            device=device,
            mode=args.mode,
            teacher_forced_actions=sample.get("future_actions"),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            frame_token_length=args.frame_token_length,
            image_start_idx=args.image_start_idx,
            image_token_count=args.image_token_count,
        )
        result["run_id"] = sample.get("run_id", str(index))
        records.append(result)
        print(f"[rollout] {index + 1}/{len(samples)} {result['run_id']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "gen_len": args.gen_len, "records": records}, f, indent=2)
    print(json.dumps({"num_records": len(records), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
