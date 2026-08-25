#!/usr/bin/env python3
"""
从 FDM checkpoint 生成图像并保存为 PNG。
用法: python scripts/gen_images.py --checkpoint rlwm-checkpoints/three_body_trajectory/fdm_iter0/final --output outputs/gen_images
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from PIL import Image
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


def gen_images(checkpoint, data_root, output_dir, num_samples=4):
    device = torch.device("cuda:0")
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print(f"Loading model: {checkpoint}")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16,
        use_cache=True, low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # VQ decoder
    vae_cfg = str(SRC_ROOT / "vision_tokenizers/chameleon/vqgan.yaml")
    vae_ckpt = str(SRC_ROOT / "vision_tokenizers/chameleon/vqgan.ckpt")
    image_decoder = ChameleonImageTokenizer(vae_cfg, vae_ckpt, device="cuda:0")

    # Load dataset
    ds_path = os.path.join(data_root, "tokenized/trajectory_fdm/train/hf_dataset")
    ds = load_from_disk(ds_path)
    print(f"Dataset: {len(ds)} samples")

    logits_processor = LogitsProcessorList([LiquidImageTokenLogitsProcessor()])

    for idx in range(num_samples):
        sample = ds[idx]
        prompt_ids = torch.tensor(sample["fdp_prompt_ids"], dtype=torch.long).unsqueeze(0).to(device)
        gt_action = sample.get("raw_action", "N/A")
        print(f"\n=== Sample {idx} (transition {sample['transition_id']}) ===")
        print(f"Action: {gt_action[:200]}...")

        with torch.no_grad():
            gen_out = model.generate(
                input_ids=prompt_ids,
                max_new_tokens=2048,
                min_new_tokens=2048,
                do_sample=True,
                temperature=0.1,   # lower = more deterministic, less error compounding
                top_p=0.9,
                top_k=16,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=logits_processor,
                use_cache=True,
            )

        # Extract generated tokens (2048 image tokens)
        gen_tokens = gen_out[0, prompt_ids.shape[1]:]  # [2048]
        vq_ids = (gen_tokens - 256000).cpu()  # shift to VQ range [0, 8191]

        # Split into 2 frames (1024 each)
        frame1_ids = vq_ids[:1024].unsqueeze(0)
        frame2_ids = vq_ids[1024:].unsqueeze(0)

        frame1 = image_decoder.decode(frame1_ids.to(device))[0]
        frame2 = image_decoder.decode(frame2_ids.to(device))[0]

        f1_path = os.path.join(output_dir, f"sample{idx}_frame1.png")
        f2_path = os.path.join(output_dir, f"sample{idx}_frame2.png")
        frame1.save(f1_path)
        frame2.save(f2_path)
        print(f"Saved: {f1_path}, {f2_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_root",
                        default="/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes")
    parser.add_argument("--output", default="outputs/gen_images")
    parser.add_argument("--num", type=int, default=4)
    args = parser.parse_args()
    gen_images(args.checkpoint, args.data_root, args.output, args.num)