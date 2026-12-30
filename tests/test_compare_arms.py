from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _write_eval(path, records, summary=None):
    payload = {
        "summary": summary or {},
        "records": records,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _base_record(run_id, split, **values):
    record = {
        "run_id": run_id,
        "transition_id": f"{run_id}-t",
        "window_start": 0,
        "horizon": 2,
        "split": split,
    }
    record.update(values)
    return record


def _build_inputs(root, *, copy_source_rate=0.0):
    arms_dir = root / "arms"
    arms_dir.mkdir(parents=True)
    specs = []
    seeds = ("42", "43", "44")
    runs = [f"r{index}" for index in range(4)]

    def add(name, seed, records, summary=None):
        path = arms_dir / f"{name}_{seed}.json"
        _write_eval(path, records, summary)
        specs.extend(["--arm", f"{name}@{seed}={path}"])

    for seed in seeds:
        seed_offset = int(seed) - 42
        h1_records = []
        for run_index, run_id in enumerate(runs):
            delta = -0.5 - 0.01 * run_index - 0.001 * seed_offset
            h1_records.append(
                _base_record(
                    run_id,
                    "val",
                    nll_delta_true_minus_length_matched=delta,
                    ranking_accuracy=0.9,
                    plan_true_empty=0.0,
                    plan_ranking_no_plan_scored=0.0,
                )
            )
        add("pam_full", seed, h1_records)

        cand_records = []
        ctrl_records = []
        for run_index, run_id in enumerate(runs):
            jitter = 0.01 * run_index
            cand_records.append(
                _base_record(
                    run_id,
                    "val",
                    teacher_nll=1.0 + jitter,
                    teacher_token_accuracy=0.8,
                    action_pairwise_normalized_edit_distance=0.7,
                    empty_plan_rate=0.0,
                    action_invalid_format_rate=0.0,
                )
            )
            ctrl_records.append(
                _base_record(
                    run_id,
                    "val",
                    teacher_nll=1.5 + jitter,
                    teacher_token_accuracy=0.6,
                    action_pairwise_normalized_edit_distance=0.8,
                    empty_plan_rate=0.0,
                    action_invalid_format_rate=0.0,
                )
            )
        add("full", seed, cand_records)
        add("no_pam_reward", seed, ctrl_records)

        lpips_summary = {"lpips_available": True, "require_lpips": True}
        h3_candidate = []
        h3_copy = []
        h3_no_pam = []
        h3_support = []
        for run_index, run_id in enumerate(runs):
            jitter = 0.01 * run_index
            common = {
                "background_lpips": 0.1 + jitter,
                "valid_image_rate": 1.0,
                "blank_corrupt_rate": 0.0,
                "motion_metric_coverage": 1.0,
                "collapse_screen_failure_rate": 0.0,
            }
            h3_candidate.append(
                _base_record(
                    run_id,
                    "val",
                    motion_lpips=0.1 + jitter,
                    source_copy_rate=copy_source_rate,
                    **common,
                )
            )
            control_common = {
                "background_lpips": 0.1 + jitter,
                "valid_image_rate": 1.0,
                "blank_corrupt_rate": 0.0,
                "motion_metric_coverage": 1.0,
                "collapse_screen_failure_rate": 0.0,
            }
            h3_copy.append(
                _base_record(
                    run_id,
                    "val",
                    motion_lpips=0.3 + jitter,
                    source_copy_rate=0.0,
                    **control_common,
                )
            )
            h3_no_pam.append(
                _base_record(
                    run_id,
                    "val",
                    motion_lpips=0.35 + jitter,
                    source_copy_rate=0.0,
                    **control_common,
                )
            )
            h3_support.append(
                _base_record(
                    run_id,
                    "val",
                    motion_lpips=0.4 + jitter,
                    source_copy_rate=0.0,
                    **control_common,
                )
            )
        add("full_fdm_pam", seed, h3_candidate, lpips_summary)
        add("full_fdm_copy", seed, h3_copy, lpips_summary)
        add("no_pam_reward_fdm_pam", seed, h3_no_pam, lpips_summary)
        add("two_body_fdm_copy", seed, h3_support, lpips_summary)

        test_candidate = []
        test_control = []
        for run_index, run_id in enumerate(runs):
            jitter = 0.01 * run_index
            test_candidate.append(
                _base_record(run_id, "id_test", motion_lpips=0.1 + jitter)
            )
            test_control.append(
                _base_record(run_id, "id_test", motion_lpips=0.3 + jitter)
            )
        add("full_fdm_pam_test", seed, test_candidate, lpips_summary)
        add("full_fdm_copy_test", seed, test_control, lpips_summary)
    return specs


def _run_compare(root, specs, *, samples=250):
    output = root / "report"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "compare_arms.py"),
        *specs,
        "--output_dir",
        str(output),
        "--bootstrap_samples",
        str(samples),
        "--seed",
        "42",
        "--h4_candidate",
        "full_fdm_pam_test",
        "--h4_control",
        "full_fdm_copy_test",
        "--h4_locked_test",
        "--freeze_id",
        "freeze-1",
        "--physical_labels_verified",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result, output


def test_compare_arms_all_gates_claim_eligible(tmp_path):
    specs = _build_inputs(tmp_path)
    result, output = _run_compare(tmp_path, specs)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads((output / "gate_report.json").read_text())
    assert report["claim_eligible"] is True
    assert all(gate["passed"] for gate in report["gates"].values())
    assert report["gates"]["H3"]["evidence"]["intersection_union"] is True
    assert abs(report["gates"]["H2"]["evidence"]["diversity_ratio"] - 0.875) < 1e-9
    assert (output / "gate_report.md").exists()
    assert (output / "gate_summary.csv").exists()


def test_compare_arms_guardrail_and_holm_block_claim(tmp_path):
    specs = _build_inputs(tmp_path, copy_source_rate=0.2)
    result, output = _run_compare(tmp_path, specs)
    assert result.returncode == 1
    report = json.loads((output / "gate_report.json").read_text())
    assert report["claim_eligible"] is False
    h3 = report["gates"]["H3"]
    assert h3["base_passed"] is False
    assert h3["checks"]["copy"]["source_copy_rate_upper_bound"] is False
    assert any("source_copy_rate" in reason for reason in h3["reasons"])


def test_compare_arms_merges_disjoint_split_files(tmp_path):
    script = ROOT / "scripts" / "compare_arms.py"
    spec = importlib.util.spec_from_file_location("compare_arms_merge_under_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    first = tmp_path / "id_test.json"
    second = tmp_path / "ood_test.json"
    _write_eval(first, [_base_record("r0", "id_test", motion_lpips=0.1)], {"lpips_available": True, "require_lpips": True})
    _write_eval(second, [_base_record("r0", "ood_test", motion_lpips=0.2)], {"lpips_available": True})
    merged = module.parse_arm_specs(
        [f"full_fdm_pam_test@42={first}", f"full_fdm_pam_test@42={second}"]
    )
    arm = merged["full_fdm_pam_test"]["42"]
    assert [record["split"] for record in arm.records] == ["id_test", "ood_test"]
    assert arm.summary == {"lpips_available": True, "require_lpips": True}
    with pytest.raises(ValueError, match="duplicate arm/seed/split"):
        module.parse_arm_specs(
            [f"full_fdm_pam_test@42={first}", f"full_fdm_pam_test@42={first}"]
        )


def test_compare_arms_allow_failure_writes_blocked_report(tmp_path):
    specs = _build_inputs(tmp_path, copy_source_rate=0.2)
    output = tmp_path / "report"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "compare_arms.py"),
        *specs,
        "--output_dir",
        str(output),
        "--bootstrap_samples",
        "50",
        "--seed",
        "42",
        "--allow_failure",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads((output / "gate_report.json").read_text())
    assert report["claim_eligible"] is False
