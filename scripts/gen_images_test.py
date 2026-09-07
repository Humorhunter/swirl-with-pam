#!/usr/bin/env python3
"""
控制变量测试：隔离 模型大小 / 数据集 / 输出帧数 三个变量。
用法:
  python scripts/gen_images_test.py --checkpoint <CKPT> --data <domino|picobanana> --gen_len <1|2>
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList, LogitsProcessor
from datasets import load_from_disk

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))
from image_tokenizer import ChameleonImageTokenizer


class LiquidImageTokenLogitsProcessor(LogitsProcessor):
    def __init__(self, start_idx=256000, token_count=8192):
        self.start_idx = start_idx
        self.end_idx = start_idx + token_count

    def __call__(self, input_ids, scores):
        scores[:, :self.start_idx] = -float("inf")
        if scores.shape[1] > self.end_idx:
            scores[:, self.end_idx:] = -float("inf")
        return scores


def get_prompt(sample, data_source):
    """Extract the prompt (ending with <boi>) from a tokenized sample."""
    if data_source == "domino":
        return torch.tensor(sample["fdp_prompt_ids"], dtype=torch.long)
    elif data_source == "picobanana":
        ids = sample["input_ids"]
        labels = sample["labels"]
        first_visible = next(i for i, l in enumerate(labels) if l != -100)
        return torch.tensor(ids[:first_visible], dtype=torch.long)
    else:
        raise ValueError(f"Unknown data_source: {data_source}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, choices=["domino", "picobanana"])
    parser.add_argument("--gen_len", type=int, required=True, choices=[1, 2])
    parser.add_argument("--num", type=int, default=3)
    parser.add_argument("--output", default="outputs/gen_test")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    os.makedirs(args.output, exist_ok=True)

    print(f"Loading model: {args.checkpoint}")
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16,
        use_cache=True, low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    vae_cfg = str(SRC_ROOT / "vision_tokenizers/chameleon/vqgan.yaml")
    vae_ckpt = str(SRC_ROOT / "vision_tokenizers/chameleon/vqgan.ckpt")
    image_decoder = ChameleonImageTokenizer(vae_cfg, vae_ckpt, device="cuda:0")

    if args.data == "domino":
        ds = load_from_disk(
            "/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes/tokenized/trajectory_fdm/train/hf_dataset"
        )
    else:
        ds = load_from_disk(
            "/villa/huangyt24-srt/swirl/datasets/pico-banana-400k/tokenized_liquid_short_action_fdp"
        )
    print(f"Dataset ({args.data}): {len(ds)} samples, gen_len={args.gen_len}")

    gen_tokens = args.gen_len * 1024
    logits_processor = LogitsProcessorList([LiquidImageTokenLogitsProcessor()])

    for idx in range(args.num):
        sample = ds[idx]
        prompt = get_prompt(sample, args.data).unsqueeze(0).to(device)
        print(f"\n=== Sample {idx} (prompt len={prompt.shape[1]}) ===")

        with torch.no_grad():
            gen_out = model.generate(
                input_ids=prompt,
                max_new_tokens=gen_tokens,
                min_new_tokens=gen_tokens,
                do_sample=True,
                temperature=0.1,
                top_p=0.9,
                top_k=16,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=logits_processor,
                use_cache=True,
            )

        gen = gen_out[0, prompt.shape[1]:]
        vq = (gen - 256000).cpu()

        for f in range(args.gen_len):
            frame = image_decoder.decode(vq[f*1024:(f+1)*1024].unsqueeze(0).to(device))[0]
            path = os.path.join(args.output, f"sample{idx}_frame{f+1}.png")
            frame.save(path)
            print(f"  Saved: {path}")


if __name__ == "__main__":
    main()
