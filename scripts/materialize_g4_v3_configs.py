#!/usr/bin/env python3
"""Materialize the post-G2-v3 G4 three-body protocol configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from materialize_paper_configs import arm_config, gate_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = REPO_ROOT / "configs" / "experiments" / "paper_pam_matrix.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "configs" / "experiments"


def v3_arm_config(arm: str, matrix_doc: dict) -> dict:
    config = arm_config(arm, matrix_doc)
    config["protocol"] = "g4_three_body_v3"
    config["defaults"]["arms_root"] = "${SWIRL_G4_ARMS_ROOT:-outputs/paper_pam/g4_v3}"
    config["defaults"]["output_root"] = (
        config["defaults"]["arms_root"] + f"/{arm}"
    )
    config["defaults"]["fdm_roles_root"] = (
        "${SWIRL_FDM_ROLES_ROOT:-outputs/paper_pam/recovery_g2_v3/ordinal_anchored_roles}"
    )
    for stage in config["rounds"][0]:
        if stage["type"] == "train_three_body":
            seed = stage["args"]["seed"]
            stage["fdm_checkpoint"] = f"${{fdm_roles_root}}/sft_fdm_s{seed}/final"
            stage.setdefault("args", {})["deepspeed_config"] = (
                "src/grpo/ds_config_zero2_cpu_offload.json"
            )
        if stage["type"] == "eval":
            stage.setdefault("args", {})["max_new_tokens"] = 256
    return config


def v3_gate_config(matrix_doc: dict) -> dict:
    config = gate_config(matrix_doc)
    config["protocol"] = "g4_three_body_v3"
    config["defaults"]["arms_root"] = "${SWIRL_G4_ARMS_ROOT:-outputs/paper_pam/g4_v3}"
    config["defaults"]["output_root"] = (
        config["defaults"]["arms_root"] + "/gates/validation"
    )
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    matrix_doc = json.loads(args.matrix.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "paper_pam_g4_v3_two_body.json": v3_arm_config("two_body", matrix_doc),
        "paper_pam_g4_v3_no_pam_reward.json": v3_arm_config(
            "no_pam_reward", matrix_doc
        ),
        "paper_pam_g4_v3_full.json": v3_arm_config("full", matrix_doc),
        "paper_pam_g4_v3_gate_val.json": v3_gate_config(matrix_doc),
    }
    for name, payload in payloads.items():
        path = args.output_dir / name
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
