from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch


def test_env_expansion_supports_defaults_and_nested_values():
    from experiment_pipeline.common import ConfigError, expand_env

    payload = {
        "a": "${TEST_A}/x",
        "b": "${TEST_B:-fallback}",
        "nested": ["${TEST_A}", {"c": "${TEST_C:-7}"}],
    }
    expanded = expand_env(payload, {"TEST_A": "hello", "TEST_B": ""})
    assert expanded == {
        "a": "hello/x",
        "b": "fallback",
        "nested": ["hello", {"c": "7"}],
    }
    with pytest.raises(ConfigError, match="MISSING"):
        expand_env("${MISSING}", {})


def test_cluster_bootstrap_and_paired_delta_are_deterministic():
    from experiment_pipeline.metrics import cluster_bootstrap_ci, paired_delta_summary

    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    clusters = ["r1", "r1", "r2", "r2", "r3", "r3"]
    first = cluster_bootstrap_ci(values, clusters, samples=200, seed=13)
    second = cluster_bootstrap_ci(values, clusters, samples=200, seed=13)
    assert first == second
    assert first["n"] == 6
    assert first["num_clusters"] == 3
    assert first["mean"] == pytest.approx(0.35)
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]

    paired = paired_delta_summary(
        [0.5, 0.7, 0.9], [0.4, 0.6, 0.8], ["a", "b", "c"], samples=50, seed=1
    )
    assert paired["mean"] == pytest.approx(0.1)
    assert paired["win_rate"] == 1.0
    assert paired["tie_rate"] == 0.0
    with pytest.raises(ValueError, match="same length"):
        paired_delta_summary([1.0], [1.0, 2.0])


def test_tracking_disabled_writes_local_metrics_metadata_and_callback(tmp_path):
    from experiment_pipeline.tracking import (
        ExperimentTracker,
        TrackingSettings,
        make_trainer_callback,
    )

    settings = TrackingSettings(
        project="test-project",
        mode="disabled",
        run_name="run-a",
        log_dir=str(tmp_path / "tracking"),
        tags=["unit"],
    )
    tracker = ExperimentTracker(settings, config={"seed": 42})
    assert tracker.mode == "disabled"
    assert tracker.swanlab_error is None

    record = tracker.log(
        {
            "train/loss": 0.25,
            "train/bad": float("nan"),
            "nested": {"acc": 0.75},
            "flag": True,
        },
        step=3,
    )
    assert record["step"] == 3
    assert record["metrics"]["train/loss"] == 0.25
    assert record["metrics"]["train/bad"] is None
    assert record["metrics"]["nested/acc"] == 0.75

    callback = make_trainer_callback(tracker)

    class State:
        global_step = 4
        runtime = 12.5

    class Args:
        pass

    callback.on_log(Args(), State(), None, logs={"loss": 0.1, "eval_acc": 0.9, "total_flos": 5})
    callback.on_train_end(Args(), State(), None)

    lines = [
        json.loads(line)
        for line in (tmp_path / "tracking" / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(item["metrics"].get("train/loss") == 0.1 for item in lines)
    assert any(item["metrics"].get("eval/acc") == 0.9 for item in lines)
    assert any(item["metrics"].get("train/runtime_sec") == 12.5 for item in lines)

    tracker.finish("failed", "boom")
    meta = json.loads((tmp_path / "tracking" / "run_meta.json").read_text())
    assert meta["status"] == "failed"
    assert meta["error"] == "boom"
    assert meta["resolved_mode"] == "disabled"


def test_stage_runner_skip_force_failure_and_dry_run(tmp_path):
    from experiment_pipeline.stage import StageRunner

    calls = []

    def action(stage_dir: Path):
        calls.append(stage_dir)
        artifact = stage_dir / "artifact.txt"
        artifact.write_text("ok")
        return {
            "summary": {"value": 3},
            "metrics": {"m": 3},
            "artifacts": {"artifact": str(artifact)},
        }

    runner = StageRunner(tmp_path, "demo", {"config": 1})
    dry = StageRunner(tmp_path, "demo", {"config": 1}, dry_run=True).run(
        "dry", action
    )
    assert dry["status"] == "planned"
    assert not (tmp_path / "stages" / "demo").exists()
    assert calls == []

    first = runner.run("run", action)
    assert first["status"] == "succeeded"
    assert len(calls) == 1
    assert runner.completed()
    assert runner.completed_summary() == {"value": 3}

    second = runner.run("run", action)
    assert second["status"] == "succeeded"
    assert second.get("skipped") is True
    assert len(calls) == 1

    forced = StageRunner(tmp_path, "demo", {"config": 1}, force=True)
    third = forced.run("run", action)
    assert third["status"] == "succeeded"
    assert len(calls) == 2

    def broken(stage_dir: Path):
        raise RuntimeError("intentional")

    bad = StageRunner(tmp_path, "broken", {"x": 1})
    with pytest.raises(RuntimeError, match="intentional"):
        bad.run("broken", broken)
    status = bad.load_status()
    assert status["status"] == "failed"
    assert "RuntimeError: intentional" in status["error"]
    assert "Traceback" in status["traceback"]


def test_data_audit_raw_and_tokenized_tiny_dataset(tmp_path):
    from datasets import Dataset

    from experiment_pipeline.data_audit import (
        audit_raw_dataset,
        audit_tokenized_datasets,
    )

    root = tmp_path / "data"
    (root / "transitions" / "count").mkdir(parents=True)
    (root / "vq_tokens" / "dominoes" / "run1").mkdir(parents=True)
    actions = ["push left", "lift cube", "rotate"]
    transition_rows = []
    action_rows = []
    for index, action in enumerate(actions):
        transition_id = f"t{index}"
        transition_rows.append(
            {
                "transition_id": transition_id,
                "run_id": "run1",
                "frame_from": index,
                "frame_to": index + 1,
                "split": "train",
                "step": index,
            }
        )
        action_rows.append(
            {"transition_id": transition_id, "action": action}
        )
    (root / "transitions" / "count" / "transitions.jsonl").write_text(
        "\n".join(json.dumps(row) for row in transition_rows) + "\n"
    )
    (root / "vq_tokens" / "actions_index.jsonl").write_text(
        "\n".join(json.dumps(row) for row in action_rows) + "\n"
    )
    for frame in range(4):
        torch.save(
            torch.tensor([frame, frame + 10], dtype=torch.long),
            root / "vq_tokens" / "dominoes" / "run1" / f"{frame:04d}.pt",
        )

    raw = audit_raw_dataset(
        root, context_len=2, gen_len=1, check_vq_files=True
    )
    assert raw["passed"] is True, raw["errors"]
    assert raw["summary"]["num_windows"] == 1
    assert raw["summary"]["num_valid_transitions"] == 3

    eoi = 999
    eos = 998
    frame_length = 2
    frames = [[frame, frame + 10] for frame in range(4)]
    future_ids = frames[3] + [eoi]
    common = {
        "transition_id": "t0",
        "run_id": "run1",
        "window_start": 0,
        "split": "train",
        "past_actions": ["push left", "lift cube"],
        "future_actions": ["rotate"],
        "past_action_ids": [1, 2],
        "future_action_ids": [3, 4],
        "action_ids": [3, 4],
        "raw_action": "rotate",
        "frame_image_ids": frames,
        "future_image_ids": future_ids,
        "future_action_segments": [[3, 4]],
        "num_past_frames": 3,
        "num_future_frames": 1,
        "source_image_ids": frames[2],
        "target_image_ids": frames[3],
        "transition_ids": ["t0", "t1", "t2"],
        "past_frame_indices": [0, 1, 2],
        "future_frame_indices": [3],
        "past_frame_paths": [
            "frames/dominoes/run1/0000.png",
            "frames/dominoes/run1/0001.png",
            "frames/dominoes/run1/0002.png",
        ],
        "future_frame_paths": ["frames/dominoes/run1/0003.png"],
    }
    task_samples = {
        "fdm": {**common, "fdp_prompt_ids": [5, 6]},
        "idm": {**common, "idp_prompt_ids": [5, 7]},
        "pam": {
            **common,
            "pam_prompt_ids": [5, 8],
            "reward_prompt_ids": [5, 9],
        },
    }
    for task, sample in task_samples.items():
        dataset = Dataset.from_list([sample])
        dataset.save_to_disk(
            str(root / "tokenized" / f"trajectory_{task}" / "train" / "hf_dataset")
        )

    tokenized = audit_tokenized_datasets(
        root,
        context_len=2,
        gen_len=1,
        frame_token_length=frame_length,
        eoi_id=eoi,
        eos_id=eos,
        tasks=("fdm", "idm", "pam"),
        splits=("train",),
        include_sft=False,
        require_splits=("train",),
    )
    assert tokenized["passed"] is True, tokenized["errors"]
    assert tokenized["summary"]["num_samples_total"] == 3
    assert tokenized["summary"]["num_invalid_samples_total"] == 0

    prompts = {"fdm": [5, 6], "idm": [5, 7], "pam": [5, 8]}
    targets = {
        "fdm": future_ids + [eos],
        "idm": [3, 4, eos],
        "pam": [3, 4, eos],
    }
    for task in prompts:
        prompt = prompts[task]
        target = targets[task]
        sft_sample = {
            "input_ids": prompt + target,
            "labels": [-100] * len(prompt) + target,
            "attention_mask": [1] * (len(prompt) + len(target)),
            "task": task,
            "transition_id": "t0",
            "run_id": "run1",
        }
        Dataset.from_list([sft_sample]).save_to_disk(
            str(
                root
                / "tokenized"
                / f"trajectory_sft_{task}"
                / "train"
                / "hf_dataset"
            )
        )
    sft_audit = audit_tokenized_datasets(
        root,
        context_len=2,
        gen_len=1,
        frame_token_length=frame_length,
        eoi_id=eoi,
        eos_id=eos,
        tasks=("fdm", "idm", "pam"),
        splits=("train",),
        include_sft=True,
        require_splits=("train",),
    )
    assert sft_audit["passed"] is True, sft_audit["errors"]
    for task in prompts:
        entry = sft_audit["sft"]["task_specific"][f"{task}/train"]
        assert entry["invalid_samples"] == 0, entry["field_errors"]


def test_reward_audit_variants_selection_roles_and_metrics(tmp_path):
    from experiment_pipeline.reward_audit import (
        audit_checkpoint_roles,
        audit_metrics,
        make_variant_plans,
        select_audit_samples,
    )

    sample = {
        "transition_id": "t0",
        "run_id": "run1",
        "past_actions": ["a0", "a1"],
        "future_actions": ["f0", "f1"],
    }
    plans = make_variant_plans(
        sample, ["f0", "f1"], noop_text="no change"
    )
    assert set(plans) == {
        "true",
        "copy",
        "noop",
        "no_plan",
        "shuffled",
        "length_matched",
        "perturb_1",
        "perturb_2",
    }
    assert plans["no_plan"] == []
    assert plans["true"] == ["f0", "f1"]
    assert plans["copy"] == ["a1", "a1"]
    assert plans["noop"] == ["no change", "no change"]
    assert plans["true"] != plans["perturb_1"] != plans["perturb_2"]

    records = [{"transition_id": f"t{i}", "run_id": "r"} for i in range(5)]
    selected_a = select_audit_samples(records, max_samples=3, seed=7)
    selected_b = select_audit_samples(list(reversed(records)), max_samples=3, seed=7)
    assert [x["transition_id"] for x in selected_a] == [
        x["transition_id"] for x in selected_b
    ]

    policy = tmp_path / "policy"
    reward = tmp_path / "reward"
    ref = tmp_path / "ref"
    for path in (policy, reward, ref):
        path.mkdir()
    bad = audit_checkpoint_roles(
        reward_model_path=str(reward),
        policy_model_path=str(policy),
        ref_model_path=str(ref),
    )
    assert bad["passed"] is True
    same = audit_checkpoint_roles(
        reward_model_path=str(policy),
        policy_model_path=str(policy),
        ref_model_path=str(ref),
    )
    assert same["passed"] is False
    assert same["checks"]["reward_distinct_from_policy"] is False

    metrics = audit_metrics(
        {
            "passed": True,
            "dataset": {"num_selected": 2},
            "reasons": [],
            "variants": {"true": {"mean": 1.0}},
            "paired_deltas_true_minus_variant": {"copy": {"ci_low": 0.1}},
            "checks": {"all_scores_finite": True},
        }
    )
    assert metrics["reward_audit/passed"] == 1
    assert metrics["reward_audit/check/all_scores_finite"] == 1
    assert metrics["reward_audit/delta/copy/ci_low"] == 0.1


def test_tracker_from_env_non_main_rank_is_noop_without_files(tmp_path, monkeypatch):
    from experiment_pipeline.tracking import NullTracker, tracker_from_env

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("SWIRL_TRACK_MODE", "disabled")
    tracker = tracker_from_env(
        project="unit",
        run_name="rank1",
        log_dir=tmp_path / "tracking",
    )
    assert isinstance(tracker, NullTracker)
    tracker.log({"train/loss": 1.0})
    tracker.finish("success")
    assert not (tmp_path / "tracking").exists()


def test_tracker_metadata_records_config(tmp_path, monkeypatch):
    from experiment_pipeline.tracking import ExperimentTracker, TrackingSettings

    monkeypatch.setenv("SWIRL_TRACK_MODE", "disabled")
    tracker = ExperimentTracker(
        TrackingSettings(mode="disabled", log_dir=tmp_path / "tracking", run_name="cfg"),
        config={"seed": 42, "path": tmp_path},
    )
    tracker.finish("success")
    import json

    meta = json.loads((tmp_path / "tracking" / "run_meta.json").read_text())
    assert meta["config"]["seed"] == 42
    assert meta["config"]["path"] == str(tmp_path)


def test_ensure_writable_output_root_rejects_read_only_directories(tmp_path):
    from experiment_pipeline.common import ensure_writable_output_root

    writable = ensure_writable_output_root(tmp_path / "new_output")
    assert writable == (tmp_path / "new_output").resolve()

    read_only = tmp_path / "read_only"
    read_only.mkdir()
    read_only.chmod(0o555)
    try:
        with pytest.raises(PermissionError, match="not writable"):
            ensure_writable_output_root(read_only)
    finally:
        read_only.chmod(0o755)


def test_reward_audit_proportional_nested_checks_use_transition_majority(tmp_path):
    from experiment_pipeline.reward_audit import run_reward_audit

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(char) for char in text]

    records = [
        {
            "run_id": f"run{index}",
            "transition_id": f"t{index}",
            "past_actions": [f"p{index}"],
            "future_actions": [f"a{index}", f"b{index}", f"c{index}"],
        }
        for index in range(10)
    ]

    class Scorer:
        def score(self, completions, metadata):
            values = []
            for meta in metadata:
                variant = meta["variant"]
                index = int(str(meta["transition_id"])[1:])
                if variant == "true":
                    values.append(10.0 + 0.001 * index)
                elif variant in {"copy", "noop", "shuffled", "length_matched"}:
                    values.append(1.0 + 0.001 * index)
                elif variant == "perturb_1":
                    values.append(
                        (7.2 if index < 6 else 6.9) + 0.001 * index
                    )
                elif variant == "perturb_2":
                    values.append(7.0 + 0.001 * index)
                else:
                    values.append(0.0)
            return torch.tensor(values, dtype=torch.float32)

    summary = run_reward_audit(
        records,
        Scorer(),
        Tokenizer(),
        max_samples=10,
        seed=42,
        bootstrap=64,
        output_dir=tmp_path / "proportional",
        perturbation_mode="nested",
        criterion_mode="proportional",
        nested_win_rate_threshold=0.60,
        nested_chain_win_rate_threshold=0.60,
    )
    assert summary["nested_ordering"]["perturb_1_gt_perturb_2_wins"] == 6
    assert summary["nested_ordering"]["perturb_1_gt_perturb_2_win_rate"] == 0.6
    assert summary["nested_ordering"]["chain_true_gt_perturb_1_gt_perturb_2_win_rate"] == 0.6
    assert summary["checks"]["nested_p1_gt_p2_win_rate_ge_threshold"] is True
    assert summary["checks"]["nested_chain_win_rate_ge_threshold"] is True
    assert summary["checks"]["nested_mean_perturb_1_gt_perturb_2"] is True
    assert "monotonic_perturb_1_gt_perturb_2" not in summary["checks"]
    assert summary["passed"] is True, summary["reasons"]


def test_reward_audit_uses_other_run_bank_and_checks_monotonicity(tmp_path):
    from experiment_pipeline.reward_audit import run_reward_audit

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(char) for char in text]

    records = [
        {
            "run_id": f"run{index}",
            "transition_id": f"t{index}",
            "past_actions": [f"p{index}"],
            "future_actions": [f"a{index}", f"b{index}"],
        }
        for index in range(8)
    ]

    class Scorer:
        def score(self, completions, metadata):
            values = []
            for meta in metadata:
                target = list(meta["future_actions"])
                plan = list(meta["plan_actions"])
                bonus = int(hashlib.sha256(str(meta["transition_id"]).encode()).hexdigest()[:2], 16) % 5
                if plan == target:
                    base = 10.0
                elif len(plan) == len(target):
                    base = sum(
                        (6.0 if position == 0 else 4.0)
                        for position, (left, right) in enumerate(zip(plan, target))
                        if left == right
                    )
                else:
                    base = 0.0
                values.append(base + bonus)
            return torch.tensor(values, dtype=torch.float32)

    summary = run_reward_audit(
        records,
        Scorer(),
        Tokenizer(),
        max_samples=8,
        seed=42,
        bootstrap=64,
        output_dir=tmp_path / "reward_audit",
    )
    assert summary["passed"] is True, summary["reasons"]
    assert summary["checks"]["monotonic_true_gt_perturb_1"] is True
    assert summary["checks"]["monotonic_perturb_1_gt_perturb_2"] is True
    assert summary["checks"]["perturbation_plans_distinct"] is True
    assert summary["checks"]["score_variance_nonzero"] is True
    assert summary["checks"]["true_gt_length_matched_ci_low_gt_zero"] is True
    assert summary["checks"]["true_gt_shuffled_mean"] is True
