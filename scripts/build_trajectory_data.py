#!/usr/bin/env python3
"""
三体序列轨迹数据构建脚本（学生C/黄元涛）。

把单步 transitions 组装成轨迹窗口，对齐 SEQ_INPUT_DESIGN 的三体设计:

  FDM:  (O_{s..s+C-1}, A_{s..s+C-1})       → 生成 O_{s+C..s+C+N-1}
  IDM:  (O_{s..s+C-1}, O_{s+C..s+C+N-1})   → 生成 A_{s+C..s+C+N-1}
  PAM:  (A_{s..s+C-1})                      → 生成 A_{s+C..s+C+N-1}

每个 run 有 8 条连续 transition（t00-t07），天然构成轨迹。
滑窗起始 s ∈ [0, 8 - (C+N)]，窗口数 = 8 - C - N + 1。

输入:
  transitions/count/transitions.jsonl   单步 transition（按 run 分组、step 有序）
  vq_tokens/actions_index.jsonl         transition_id → action
  vq_tokens/dominoes/{run}/{frame}.pt   预编码 VQ token

输出（tokenized/ 下 HF Dataset）:
  trajectory_fdm/{split}/hf_dataset     fdp_prompt_ids + action_ids
  trajectory_idm/{split}/hf_dataset     idp_prompt_ids + action_ids
  trajectory_pam/{split}/hf_dataset     pam_prompt_ids + action_ids

用法:
  python scripts/build_trajectory_data.py \
      --dataset_root <root> --context_len 3 --gen_len 2
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in [REPO_ROOT, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.append(str(p))

from utils import tokenizer_image_token, LIQUID_IMAGE_TOKEN_INDEX

# 与 VQ 编码一致的图像 token 偏移
IMAGE_VOCAB_OFFSET = 256000


# ------------------------------------------------------------------ #
# prompt 构造（对齐 src/liquid/tokenize_grpo_dataset.py 的 trajectory 方法）
# ------------------------------------------------------------------ #

def build_fdm_prompt(tokenizer, vq_tokens_list: list, actions: list) -> tuple:
    """
    FDM: 交错 [O_0, A_0, O_1, A_1, ..., O_{C-1}, A_{C-1}] + "Predict next:<boi>"
    返回 (prompt_ids, 图像块信息)
    """
    prompt_parts = []
    for i in range(len(vq_tokens_list)):
        prompt_parts.append(f'<boi><image><eoi>  Action: {actions[i]}')
    prompt_parts.append("Predict the next observations:<boi>")
    text_prompt = "\n".join(prompt_parts)

    text_ids = tokenizer_image_token(
        text_prompt, tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt'
    )
    img_indices = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
    if len(img_indices) != len(vq_tokens_list):
        return None

    segments = []
    prev = 0
    for i, idx in enumerate(img_indices):
        segments.append(text_ids[prev:idx])
        segments.append(vq_tokens_list[i])
        prev = idx + 1
    segments.append(text_ids[prev:])
    prompt_ids = torch.cat(segments, dim=0)
    return prompt_ids


def build_idm_prompt(tokenizer, vq_tokens_list: list) -> torch.Tensor:
    """
    IDM: <boi><image><eoi> * (C+N) + "\nInfer the actions:<eos>"
    """
    prompt_text = '<boi><image><eoi>' * len(vq_tokens_list) + "\nInfer the actions:<eos>"
    text_ids = tokenizer_image_token(
        prompt_text, tokenizer, LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt'
    )
    img_indices = [-1] + torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0].tolist() + [text_ids.shape[0]]
    if len(vq_tokens_list) != (len(img_indices) - 2):
        return None

    segments = []
    for i in range(len(vq_tokens_list) + 1):
        segments.append(text_ids[img_indices[i] + 1 : img_indices[i + 1]])
        if i < len(vq_tokens_list):
            segments.append(vq_tokens_list[i])
    return torch.cat(segments, dim=0)


def build_pam_prompt(tokenizer, past_actions: list) -> torch.Tensor:
    """PAM: "Action history: A_0  A_1 ... A_{C-1}\nPredict the next actions:<eos>" """
    past_str = "  ".join(past_actions)
    prompt_text = f"Action history: {past_str}\nPredict the next actions:<eos>"
    return torch.tensor(tokenizer.encode(prompt_text, add_special_tokens=False), dtype=torch.long)


# ------------------------------------------------------------------ #
# 主流程
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=str,
                        default="/home/huangyt24-srt/swirl/models/Liquid_V1_7B")
    parser.add_argument("--context_len", type=int, default=3,
                        help="Context transitions (observations+actions) in window")
    parser.add_argument("--gen_len", type=int, default=2,
                        help="Future transitions to predict in window")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Testing: limit runs")
    args = parser.parse_args()

    random.seed(args.seed)
    root = args.dataset_root
    C, N = args.context_len, args.gen_len

    # 每个 run 只有 8 条 transition，窗口需要 C + N 条
    MAX_TRANSITIONS_PER_RUN = 8
    if C + N > MAX_TRANSITIONS_PER_RUN:
        raise ValueError(
            f"context_len({C}) + gen_len({N}) = {C + N} > {MAX_TRANSITIONS_PER_RUN} "
            f"(每 run 最多 {MAX_TRANSITIONS_PER_RUN} 条 transition)。"
            f"请减小 context_len 或 gen_len。"
        )
    windows_per_run = MAX_TRANSITIONS_PER_RUN - C - N + 1
    print(f"窗口配置: context={C}, gen={N}, 每 run 窗口数={windows_per_run}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side='left')
    print(f"Tokenizer: vocab={len(tokenizer)}")

    # ---- 读取 transitions（按 run 分组、按 step 排序） ----
    transitions_file = root / "transitions" / "count" / "transitions.jsonl"
    run_transitions = defaultdict(list)
    with open(transitions_file) as f:
        for line in f:
            t = json.loads(line)
            run_transitions[t["run_id"]].append(t)
    # 按 step 排序
    for run_id in run_transitions:
        run_transitions[run_id].sort(key=lambda t: t["step"])
    print(f"Runs: {len(run_transitions)}")

    if args.limit:
        run_transitions = dict(list(run_transitions.items())[:args.limit])
        print(f"[TEST] Limited to {len(run_transitions)} runs")

    # ---- 读取 actions ----
    actions_file = root / "vq_tokens" / "actions_index.jsonl"
    actions_map = {}
    with open(actions_file) as f:
        for line in f:
            r = json.loads(line)
            actions_map[r["transition_id"]] = r["action"]
    print(f"Actions: {len(actions_map)}")

    # ---- 加载 VQ token（缓存 per run） ----
    vq_root = root / "vq_tokens" / "dominoes"
    vq_cache = {}

    def get_vq(run_id, frame):
        """加载某帧的 VQ token（帧号 4 位补零）。"""
        key = (run_id, frame)
        if key not in vq_cache:
            vq_cache[key] = torch.load(
                vq_root / run_id / f"{frame:04d}.pt", map_location='cpu'
            )
        return vq_cache[key]

    # ---- 滑窗构建 ----
    fdm_data, idm_data, pam_data = [], [], []
    skipped = 0

    for run_id, trans in run_transitions.items():
        m = len(trans)  # 每个 run 8 条 transition
        if m < C + N:
            skipped += 1
            continue

        for s in range(m - C - N + 1):
            # 窗口内 transition: [s, s+C+N-1]
            past_trans = trans[s : s + C]
            future_trans = trans[s + C : s + C + N]

            # 观测帧号
            #   past: T_s.input=O_s, ..., T_{s+C-1}.input=O_{s+C-1}
            #   future: T_{s+C-1}.output=O_{s+C}, ..., T_{s+C+N-2}.output=O_{s+C+N-1}
            past_obs_frames = [t["frame_from"] for t in past_trans]          # [O_s..O_{s+C-1}]
            future_obs_frames = [t["frame_to"] for t in future_trans]        # [O_{s+C}..O_{s+C+N-1}]
            # 注意: future 的 frame_to 需要向后错一位才是 [O_{s+C}..]，
            # 但 transition 的 frame_to 就是下一帧，恰好连续
            #   验证: T_{s+C-1}.frame_to = O_{s+C}, 但这里取的是 future_trans 的 frame_to
            #   改为用 past 最后一帧的 frame_to + future 逐帧推进更安全
            # 修正: 用连续帧号构造
            base = past_obs_frames[-1]  # O_{s+C-1}
            dt = future_trans[0]["frame_to"] - future_trans[0]["frame_from"]  # 15
            future_obs_frames = [base + (i + 1) * dt for i in range(N)]       # [O_{s+C}..O_{s+C+N-1}]

            past_actions = [t["action"] for t in past_trans]                  # [A_s..A_{s+C-1}]
            future_actions = [t["action"] for t in future_trans]              # [A_{s+C}..A_{s+C+N-1}]

            # 校验 action 存在
            past_act_text = [actions_map.get(t["transition_id"]) for t in past_trans]
            future_act_text = [actions_map.get(t["transition_id"]) for t in future_trans]
            if None in past_act_text or None in future_act_text:
                skipped += 1
                continue

            # 加载 VQ tokens
            past_vq = [get_vq(run_id, f) for f in past_obs_frames]           # C 帧
            future_vq = [get_vq(run_id, f) for f in future_obs_frames]       # N 帧

            split = past_trans[0]["split"]

            # ---- FDM ----
            fdm_prompt = build_fdm_prompt(tokenizer, past_vq, past_act_text)
            if fdm_prompt is not None:
                fdm_action_ids = tokenizer.encode(" ".join(future_act_text), add_special_tokens=False)
                fdm_data.append({
                    "fdp_prompt_ids": fdm_prompt.numpy().tolist(),
                    "action_ids": list(fdm_action_ids),
                    "raw_action": " ".join(future_act_text),
                    "split": split,
                    "transition_id": f"{run_id}__s{s}",
                })

            # ---- IDM ----
            idm_prompt = build_idm_prompt(tokenizer, past_vq + future_vq)
            if idm_prompt is not None:
                idm_action_ids = tokenizer.encode(" ".join(future_act_text), add_special_tokens=False)
                idm_data.append({
                    "idp_prompt_ids": idm_prompt.numpy().tolist(),
                    "action_ids": list(idm_action_ids),
                    "raw_action": " ".join(future_act_text),
                    "split": split,
                    "transition_id": f"{run_id}__s{s}",
                })

            # ---- PAM ----
            pam_prompt = build_pam_prompt(tokenizer, past_act_text)
            pam_action_ids = tokenizer.encode(" ".join(future_act_text), add_special_tokens=False)
            pam_data.append({
                "pam_prompt_ids": pam_prompt.numpy().tolist(),
                "action_ids": list(pam_action_ids),
                "raw_action": " ".join(future_act_text),
                "split": split,
                "transition_id": f"{run_id}__s{s}",
            })

    print(f"\nBuilt: FDM={len(fdm_data)}, IDM={len(idm_data)}, PAM={len(pam_data)}, skipped={skipped}")

    # ---- 保存为 HF Dataset ----
    out_root = root / "tokenized"
    for task, samples in [("trajectory_fdm", fdm_data), ("trajectory_idm", idm_data), ("trajectory_pam", pam_data)]:
        for split in ["train", "val", "id_test", "ood_test"]:
            split_samples = [s for s in samples if s["split"] == split]
            if not split_samples:
                continue
            # 去掉 split 字段
            clean = [{k: v for k, v in s.items() if k != "split"} for s in split_samples]
            ds = Dataset.from_list([
                {k: (np.array(v, dtype=np.int64) if isinstance(v, list) else v)
                 for k, v in ex.items()}
                for ex in clean
            ])
            out_dir = out_root / task / split / "hf_dataset"
            ds.save_to_disk(str(out_dir))
            print(f"  {task}/{split}: {len(ds)} → {out_dir}")

    # 写 done 文件
    done = {
        "task": "三体序列轨迹数据构建 (学生C/黄元涛)",
        "context_len": C,
        "gen_len": N,
        "window_count_per_run": max(0, 8 - C - N + 1),
        "fdm_total": len(fdm_data),
        "idm_total": len(idm_data),
        "pam_total": len(pam_data),
        "skipped": skipped,
    }
    with open(out_root / "trajectory.done.json", "w") as f:
        json.dump(done, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Done. 交接文件: {out_root}/trajectory.done.json")


if __name__ == "__main__":
    main()
