#!/usr/bin/env python3
"""
VQ 编码脚本 — 将物理场景帧批量编码为 VQ tokens。

输入:  frames/ 目录（含多级子目录，每个子目录是一个场景轨迹）
输出:  vq_tokens/ 目录，保持相同目录结构，每张图存一个 .pt

用法:
  python scripts/vq_encode_frames.py \
      --frames_dir /DATA/.../frames \
      --output_dir vq_tokens \
      --num_workers 8 \
      --limit 10        # 可选：只编码前 N 个场景（测试用）
"""

import argparse
import sys
import gc
from pathlib import Path

import torch
from PIL import Image

# 确保能导入项目代码
REPO_ROOT = Path(__file__).resolve().parents[1]
for p in [REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "vision_tokenizers" / "chameleon"]:
    if str(p) not in sys.path:
        sys.path.append(str(p))


def collect_frames(frames_dir: Path) -> list:
    """收集所有 .png 帧及其相对路径"""
    frames = []
    for p in sorted(frames_dir.rglob("*.png")):
        rel = p.relative_to(frames_dir)
        frames.append((rel, p))
    return frames


def main():
    parser = argparse.ArgumentParser(description="VQ encode frames to tokens")
    parser.add_argument("--frames_dir", type=Path, required=True,
                        help="Root frames directory")
    parser.add_argument("--output_dir", type=Path, default=Path(
        "/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes/vq_tokens"),
        help="Output directory for .pt token files")
    parser.add_argument("--model_path", type=str, default="models/Liquid_V1_7B")
    parser.add_argument("--vae_config_path", type=str,
                        default="vision_tokenizers/chameleon/vqgan.yaml")
    parser.add_argument("--vae_ckpt_path", type=str,
                        default="vision_tokenizers/chameleon/vqgan.ckpt")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only encode first N scenarios (for testing)")
    parser.add_argument("--save_format", type=str, default="pt",
                        choices=["pt", "npy"],
                        help="Output format: pt (torch tensor) or npy (numpy)")
    args = parser.parse_args()

    # ---- 收集帧 ----
    frames = collect_frames(args.frames_dir)
    if not frames:
        raise FileNotFoundError(f"No .png files found under {args.frames_dir}")

    # 按场景分组（每帧的父目录 = 一个场景）
    scenarios = {}
    for rel, abs_path in frames:
        scene = rel.parent  # 相对路径的父目录 = 场景 ID
        scenarios.setdefault(str(scene), []).append((rel, abs_path))

    print(f"Total frames: {len(frames)}")
    print(f"Total scenarios: {len(scenarios)}")

    if args.limit:
        # 只取前 N 个场景
        limited = dict(list(scenarios.items())[:args.limit])
        scenarios = limited
        n_frames = sum(len(v) for v in limited.values())
        print(f"[TEST] Limiting to {len(scenarios)} scenarios ({n_frames} frames)")

    # ---- 加载 tokenizer ----
    from liquid.tokenize_grpo_dataset import LiquidGRPOPreprocessor

    tokenizer = LiquidGRPOPreprocessor(
        model_path=args.model_path,
        vae_config_path=args.vae_config_path,
        vae_checkpoint_path=args.vae_ckpt_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")

    # ---- 编码 ----
    output_root = args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)

    total = sum(len(v) for v in scenarios.values())
    done = 0
    failed = 0

    for scene_name, scene_frames in scenarios.items():
        scene_out = output_root / scene_name
        scene_out.mkdir(parents=True, exist_ok=True)

        for rel, abs_path in scene_frames:
            out_path = scene_out / f"{abs_path.stem}.{args.save_format}"
            if out_path.exists():
                done += 1
                continue  # 已编码，跳过

            try:
                img = Image.open(abs_path).convert("RGB")
                tokens = tokenizer._tokenize_image(img)  # [1024] int tensor

                if args.save_format == "pt":
                    torch.save(tokens, out_path)
                else:
                    import numpy as np
                    np.save(out_path, tokens.numpy())

                done += 1
            except Exception as e:
                failed += 1
                print(f"[ERROR] {abs_path}: {e}")

            if done % 500 == 0:
                print(f"Progress: {done}/{total} (failed={failed})", flush=True)
                gc.collect()

    print(f"\n✅ Done. Encoded {done}/{total} frames, {failed} failed.")
    print(f"Output: {output_root.resolve()}")


if __name__ == "__main__":
    main()
