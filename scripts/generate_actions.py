#!/usr/bin/env python3
"""
Action 生成脚本（学生C/黄元涛）— 从物理真值计算级联级统计，生成混合格式 Action。

输入:
  transitions/count/transitions.jsonl   Student B 构建的 70,232 条 transition（action=null）
  physics/physics_extracted/{run}/ThreeQuarter_{com,velocity,rot}.npz   物理真值

输出:
  {out_dir}/actions_index.jsonl         版本化索引: {transition_id, action}
  {out_dir}/actions.done.json           交接文件

Action 混合格式:
  {"n_moved":17,"max_disp":0.22,"avg_speed":0.13,"n_toppled":17,
   "dir":[0.52,-0.28],"dir_label":"right-forward",
   "summary":"17 dominoes move, 17 topple, cascade toward right-forward, ..."}

说明:
  - 物理统计聚合到"级联级"（整个 transition 内所有骨牌的整体行为），非逐物体
  - dir 为 XY 平面主导方向（重力沿 -Z），dir_label 为 8 方向标签
  - 不修改 transitions/（学生B 负责目录），输出到自己的 vq_tokens/ 下
"""

import argparse
import json
import sys
import datetime
from pathlib import Path

import numpy as np

# 运动/倒伏阈值
MOVE_THRESH = 1e-3        # 位移 > 1mm 视为运动
TOPPLE_ROT_THRESH = 0.3   # 四元数距离 > 0.3 视为倒下（约 34° 旋转）

# 8 方向标签（XY 平面，atan2 角度分段）
DIR_LABELS = [
    "right", "right-forward", "forward", "left-forward",
    "left", "left-backward", "backward", "right-backward",
]


def direction_label(vec_xy: np.ndarray) -> str:
    """把 XY 平面位移向量映射到 8 方向标签。

    角度约定: 0°→right(+X), 90°→forward(+Y), 180°→left(-X), -90°→backward(-Y)
    """
    x, y = vec_xy
    angle = float(np.arctan2(y, x))  # [-pi, pi]
    idx = int(round(angle / (np.pi / 4))) % 8
    return DIR_LABELS[idx]


def compute_stats(com, vel, rot, f0: int, f1: int) -> dict:
    """计算一个 transition (f0→f1) 的级联级物理统计。"""
    disp = np.linalg.norm(com[:, f1, :] - com[:, f0, :], axis=1)          # 每物体位移
    speed = np.linalg.norm(vel[:, f0:f1, :], axis=2).mean(axis=1)          # 每物体平均速度
    rot_disp = np.linalg.norm(rot[:, f1, :] - rot[:, f0, :], axis=1)      # 每物体旋转变化

    moving = disp > MOVE_THRESH
    n_moved = int(moving.sum())
    max_disp = float(disp[moving].max()) if n_moved else 0.0
    avg_speed = float(speed[moving].mean()) if n_moved else 0.0
    n_toppled = int((rot_disp > TOPPLE_ROT_THRESH).sum())

    # 主导传播方向（XY 平面）
    if n_moved:
        total_disp = (com[:, f1, :] - com[:, f0, :])[moving].sum(axis=0)
        dir_vec_xy = total_disp[:2]
        norm = float(np.linalg.norm(dir_vec_xy))
        if norm > 1e-6:
            dir_xy = [round(float(dir_vec_xy[0] / norm), 4),
                      round(float(dir_vec_xy[1] / norm), 4)]
            dir_label = direction_label(dir_vec_xy)
        else:
            dir_xy, dir_label = [0.0, 0.0], "static"
    else:
        dir_xy, dir_label = [0.0, 0.0], "static"

    return {
        "n_moved": n_moved,
        "max_disp": round(max_disp, 4),
        "avg_speed": round(avg_speed, 4),
        "n_toppled": n_toppled,
        "dir": dir_xy,
        "dir_label": dir_label,
    }


def make_summary(stats: dict) -> str:
    """把级联统计转成一句话自然语言摘要。"""
    if stats["n_moved"] == 0:
        return "Scene is static, no motion observed between the two frames."
    parts = [
        f"{stats['n_moved']} dominoes move",
        f"{stats['n_toppled']} topple",
    ]
    if stats["dir_label"] != "static":
        parts.append(f"cascade toward {stats['dir_label']}")
    parts.append(f"max displacement {stats['max_disp']}m")
    parts.append(f"avg speed {stats['avg_speed']} m/s")
    return ", ".join(parts) + "."


def make_action(stats: dict) -> str:
    """混合格式：JSON 字段 + 自然语言摘要。"""
    action = dict(stats)
    action["summary"] = make_summary(stats)
    return json.dumps(action, ensure_ascii=False)


def load_physics(dataset_root: Path, run_id: str):
    """加载一个 run 的物理数据（ThreeQuarter 相机）。"""
    base = dataset_root / "physics" / "physics_extracted" / run_id / "ThreeQuarter_"
    com = np.load(str(base) + "com.npz", allow_pickle=True)["data"]
    vel = np.load(str(base) + "velocity.npz", allow_pickle=True)["velocities"]
    rot = np.load(str(base) + "rot.npz", allow_pickle=True)["data"]
    return com, vel, rot


def main():
    parser = argparse.ArgumentParser(description="Generate actions from physics ground truth")
    parser.add_argument("--dataset_root", type=Path, required=True,
                        help="Dataset root directory")
    parser.add_argument("--transitions_file", type=Path, default=None,
                        help="Path to transitions.jsonl (default: transitions/count/transitions.jsonl)")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="Output dir for actions_index.jsonl (default: <dataset_root>/vq_tokens)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process first N transitions (testing)")
    args = parser.parse_args()

    dataset_root = args.dataset_root
    transitions_file = args.transitions_file or dataset_root / "transitions" / "count" / "transitions.jsonl"
    out_dir = args.out_dir or dataset_root / "vq_tokens"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 读取 transitions ----
    transitions = []
    with open(transitions_file) as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            transitions.append(json.loads(line))

    print(f"Loaded {len(transitions)} transitions from {transitions_file}")

    # ---- 按 run 分组（每个 run 加载一次物理数据） ----
    from collections import defaultdict
    run_transitions = defaultdict(list)
    for t in transitions:
        run_transitions[t["run_id"]].append(t)

    # ---- 计算 action ----
    results = []
    failed = []
    cache = {}

    for run_id, run_trans in run_transitions.items():
        # 加载物理数据（缓存）
        try:
            com, vel, rot = cache.get(run_id) or load_physics(dataset_root, run_id)
            cache[run_id] = (com, vel, rot)
        except Exception as e:
            failed.append(run_id)
            continue

        for t in run_trans:
            try:
                f0, f1 = t["frame_from"], t["frame_to"]
                stats = compute_stats(com, vel, rot, f0, f1)
                action = make_action(stats)
                results.append({
                    "transition_id": t["transition_id"],
                    "run_id": t["run_id"],
                    "step": t["step"],
                    "frame_from": f0,
                    "frame_to": f1,
                    "action": action,
                })
            except Exception as e:
                failed.append(t["transition_id"])

    # ---- 写入 actions_index.jsonl ----
    out_file = out_dir / "actions_index.jsonl"
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 写入 actions.done.json ----
    done = {
        "task": "Action 生成 (学生C/黄元涛)",
        "input": str(transitions_file.relative_to(dataset_root)),
        "output": str(out_file.relative_to(dataset_root)),
        "format": "mixed (JSON fields + natural language summary)",
        "fields": ["n_moved", "max_disp", "avg_speed", "n_toppled",
                   "dir", "dir_label", "summary"],
        "thresholds": {"move": MOVE_THRESH, "topple_rot": TOPPLE_ROT_THRESH},
        "transitions_total": len(transitions),
        "actions_generated": len(results),
        "failed": len(failed),
        "failed_samples": failed[:10],
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(out_dir / "actions.done.json", "w") as f:
        json.dump(done, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Done. {len(results)} actions generated, {len(failed)} failed.")
    print(f"Output: {out_file}")

    # ---- 打印样例 ----
    if results:
        print("\n样例（前 3 条）:")
        for r in results[:3]:
            print(f"  {r['transition_id']}: {r['action'][:120]}...")


if __name__ == "__main__":
    main()
