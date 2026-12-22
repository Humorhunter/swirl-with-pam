from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_run_experiment():
    path = ROOT / "scripts" / "run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_experiment_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_aggregate_eval():
    path = ROOT / "scripts" / "aggregate_eval.py"
    spec = importlib.util.spec_from_file_location("aggregate_eval_new_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_evaluate_trajectory():
    path = ROOT / "scripts" / "evaluate_trajectory.py"
    spec = importlib.util.spec_from_file_location(
        "evaluate_trajectory_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def minimal_config(tmp_path: Path, pipeline=None):
    return {
        "name": "unit_exp",
        "defaults": {
            "dataset_root": str(tmp_path / "data"),
            "model_path": str(tmp_path / "model"),
            "output_root": str(tmp_path / "out"),
            "python": sys.executable,
            "context_len": 3,
            "gen_len": 2,
            "tracking": {"project": "unit", "mode": "disabled", "tags": ["t"]},
        },
        "pipeline": pipeline
        or [
            {"name": "sft", "type": "sft", "model_path": "initial"},
            {
                "name": "train_pam",
                "type": "train_pam",
                "model_path": {"source": "stage", "name": "sft"},
                "reward_model_path": str(tmp_path / "reward"),
                "ref_model_path": str(tmp_path / "ref"),
                "idp_reward_model_path": str(tmp_path / "idp"),
                "args": {"max_completion_length": 32, "fdm_reward_weight": 1.0},
            },
            {
                "name": "train_three_body",
                "type": "train_three_body",
                "model_path": {"source": "stage", "name": "sft"},
                "args": {"num_iterations": 2, "steps_per_phase": 3},
            },
            {
                "name": "eval_fdm",
                "type": "eval",
                "task": "fdm",
                "model_path": {
                    "source": "three_body",
                    "name": "train_three_body",
                    "phase": "fdm",
                },
                "pam_model_path": {
                    "source": "three_body",
                    "name": "train_three_body",
                    "phase": "pam",
                },
                "mode": "teacher_forced",
            },
            {
                "name": "aggregate",
                "type": "aggregate",
                "inputs": ["eval_fdm"],
            },
        ],
    }


def test_load_config_expands_env_defaults_and_default_placeholders(tmp_path, monkeypatch):
    module = load_run_experiment()
    monkeypatch.setenv("UNIT_DATASET", str(tmp_path / "dataset"))
    monkeypatch.setenv("SWIRL_TRACK_MODE", "disabled")
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "name": "env_test",
                "defaults": {
                    "dataset_root": "${UNIT_DATASET}",
                    "model_path": "${UNIT_MODEL:-models/base}",
                    "output_root": "${UNIT_OUT:-outputs/run}",
                    "tracking": {"mode": "${SWIRL_TRACK_MODE:-auto}"},
                },
                "pipeline": [
                    {
                        "name": "audit",
                        "type": "audit_data",
                        "dataset_path": "${dataset_root}/tokenized/trajectory_fdm/val/hf_dataset",
                    }
                ],
            }
        )
    )
    config = module.load_config(path)
    assert config["defaults"]["dataset_root"] == str(tmp_path / "dataset")
    assert config["defaults"]["model_path"] == "models/base"
    assert config["defaults"]["tracking"]["mode"] == "disabled"
    assert config["pipeline"][0]["dataset_path"].startswith(str(tmp_path / "dataset"))


def test_checkpoint_resolution_supports_initial_stage_and_three_body(tmp_path):
    module = load_run_experiment()
    import copy

    config = copy.deepcopy(minimal_config(tmp_path))
    config["rounds"] = [config.pop("pipeline")]
    stage_specs = {
        f"r{round_index}_{name}": spec
        for round_index, name, spec in module.iter_stages(config)
    }
    ctx = module.PipelineContext(
        repo_root=Path(ROOT),
        config=config,
        defaults=config["defaults"],
        output_root=Path(tmp_path / "out"),
        round_index=0,
        stage_specs=stage_specs,
    )
    assert module.resolve_checkpoint("initial", ctx) == str(tmp_path / "model")
    assert module.resolve_checkpoint({"source": "stage", "name": "sft"}, ctx) == str(
        tmp_path / "out" / "checkpoints" / "r0_sft" / "final"
    )
    assert module.resolve_checkpoint(
        {"source": "three_body", "name": "train_three_body", "phase": "pam"},
        ctx,
    ) == str(
        tmp_path / "out" / "checkpoints" / "r0_train_three_body" / "pam_iter1" / "final"
    )
    assert module.resolve_checkpoint(
        {
            "source": "three_body",
            "name": "train_three_body",
            "phase": "fdm",
            "iteration": 0,
        },
        ctx,
    ) == str(
        tmp_path / "out" / "checkpoints" / "r0_train_three_body" / "fdm_iter0" / "final"
    )


def test_orchestrator_dry_run_plans_commands_and_checkpoints(tmp_path, capsys):
    module = load_run_experiment()
    config = minimal_config(tmp_path)
    results = module.run_pipeline(config, dry_run=True, quiet=True)
    output = capsys.readouterr().out
    assert [item["status"] for item in results] == ["planned"] * 5
    assert "r0_sft/final" in output
    assert "src/grpo_pam/train_grpo.py" in output
    assert "src/grpo/three_body_train.py" in output
    assert "scripts/evaluate_trajectory.py" in output
    assert "scripts/aggregate_eval.py" in output
    assert "--report_to none" in output
    assert not (tmp_path / "out").exists()


def test_orchestrator_blocks_test_split_without_allow_test(tmp_path, capsys):
    module = load_run_experiment()
    config = minimal_config(
        tmp_path,
        pipeline=[
            {
                "name": "eval_id",
                "type": "eval",
                "task": "fdm",
                "model_path": "initial",
                "data_path": str(tmp_path / "data" / "tokenized" / "trajectory_fdm" / "id_test" / "hf_dataset"),
            }
        ],
    )
    with pytest.raises(module.ConfigError, match="id_test/ood_test"):
        module.run_pipeline(config, dry_run=True)
    results = module.run_pipeline(config, dry_run=True, allow_test=True)
    assert [item["status"] for item in results] == ["planned"]
    assert "id_test" in capsys.readouterr().out


def test_orchestrator_resume_skip_force_and_failure_with_stubbed_command(
    tmp_path, monkeypatch, capsys
):
    module = load_run_experiment()
    from experiment_pipeline import common

    def fake_prepare(ctx, stage_key, spec, stage_dir):
        artifact = stage_dir / "artifact.json"
        code = (
            "import json,sys; "
            "from pathlib import Path; "
            "Path(sys.argv[1]).write_text(json.dumps({'ok': True}))"
        )
        return {
            "description": "stub stage",
            "command": [sys.executable, "-c", code, str(artifact)],
            "env": {},
            "artifacts": {"artifact": str(artifact)},
            "metadata": {},
        }

    monkeypatch.setattr(module, "prepare_stage", fake_prepare)
    calls = []
    original = common.run_command

    def counting_run(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(common, "run_command", counting_run)
    config = minimal_config(
        tmp_path,
        pipeline=[{"name": "stub", "type": "unknown"}],
    )
    first = module.run_pipeline(config, quiet=True)
    assert first[0]["status"] == "succeeded"
    assert len(calls) == 1
    assert first[0]["status"] != "skipped"
    status_file = Path(first[0]["stage_dir"]) / "status.json"
    assert status_file.exists()

    second = module.run_pipeline(config, quiet=True)
    assert second[0]["status"] == "succeeded"
    assert second[0]["skipped"] is True
    assert len(calls) == 1

    third = module.run_pipeline(config, force=True, quiet=True)
    assert third[0]["status"] == "succeeded"
    assert len(calls) == 2


def test_orchestrator_rejects_pam_shared_reward_and_reference(tmp_path):
    module = load_run_experiment()
    config = minimal_config(
        tmp_path,
        pipeline=[
            {
                "name": "train_pam",
                "type": "train_pam",
                "model_path": "initial",
                "reward_model_path": str(tmp_path / "same"),
                "ref_model_path": str(tmp_path / "same"),
            }
        ],
    )
    with pytest.raises(module.ConfigError, match="differ from KL reference"):
        module.run_pipeline(config, dry_run=True)


def test_repo_template_config_loads_and_dry_runs(capsys):
    module = load_run_experiment()
    config = module.load_config(ROOT / "configs" / "experiments" / "paper_pam.json")
    results = module.run_pipeline(config, dry_run=True, quiet=True)
    names = [item["stage"] for item in results]
    assert "r0_audit_data" in names
    assert "r0_train_pam" in names
    assert "r0_train_three_body" in names
    assert "r0_aggregate_eval" in names
    out = capsys.readouterr().out
    assert "pam_iter2/final" in out


def test_aggregate_eval_groups_records_with_cluster_bootstrap(tmp_path, monkeypatch):
    module = load_aggregate_eval()
    paths = []
    for index, values in enumerate(([0.2, 0.4], [0.6, 0.8])):
        path = tmp_path / f"eval_{index}.json"
        path.write_text(
            json.dumps(
                {
                    "summary": {
                        "task": "fdm",
                        "mode": "teacher_forced",
                        "data_path": "val",
                        "num_samples": 2,
                        "mean_accuracy": sum(values) / 2,
                    },
                    "records": [
                        {
                            "transition_id": f"run{index}_t{offset}",
                            "run_id": f"run{index}",
                            "split": "val",
                            "accuracy": value,
                        }
                        for offset, value in enumerate(values)
                    ],
                }
            )
        )
        paths.append(path)
    csv_path = tmp_path / "agg.csv"
    json_path = tmp_path / "agg.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate_eval.py",
            *[str(p) for p in paths],
            "--output",
            str(csv_path),
            "--output_json",
            str(json_path),
            "--bootstrap_samples",
            "100",
            "--bootstrap_seed",
            "7",
        ],
    )
    module.main()
    assert csv_path.exists()
    payload = json.loads(json_path.read_text())
    assert len(payload["rows"]) == 2
    assert "ci_low_accuracy" in payload["rows"][0]
    assert len(payload["groups"]) == 1
    group = payload["groups"][0]
    stats = group["metrics"]["accuracy"]
    assert stats["n"] == 4
    assert stats["num_clusters"] == 4
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]


def test_evaluate_copy_baselines_and_deltas():
    module = load_evaluate_trajectory()

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(char) for char in text]

    sample = {
        "transition_id": "t0",
        "run_id": "r0",
        "split": "val",
        "past_actions": ["walk", "jump"],
        "future_actions": ["jump", "jump"],
        "future_action_segments": [[1, 2], [1, 2]],
        "future_action_ids": [106, 117, 109, 112, 106, 117, 109, 112],
        "frame_image_ids": [[3, 4], [3, 4]],
        "future_image_ids": [3, 4, 9, 3, 4, 9],
        "num_past_frames": 1,
        "num_future_frames": 2,
    }
    baselines = module._copy_baselines(
        sample,
        Tokenizer(),
        task="fdm",
        image_token_length=2,
        gen_len=2,
        special_ids={9},
    )
    assert baselines["vq_copy_image_token_accuracy"] == 1.0
    assert baselines["vq_copy_image_token_mse"] == 0.0
    assert baselines["action_copy_exact_match"] == 1.0
    assert baselines["action_copy_token_accuracy"] == 1.0

    metrics = {
        "image_token_accuracy": 0.5,
        "vq_copy_image_token_accuracy": 0.25,
        "token_accuracy": 0.2,
        "action_copy_token_accuracy": 0.4,
    }
    module._add_deltas(metrics, "vq_copy")
    module._add_deltas(metrics, "action_copy")
    assert metrics["delta_image_token_accuracy_vs_vq_copy"] == pytest.approx(0.25)
    assert metrics["delta_token_accuracy_vs_action_copy"] == pytest.approx(-0.2)

    meta = module._metadata(sample, 1.5)
    assert meta == {
        "transition_id": "t0",
        "run_id": "r0",
        "split": "val",
        "eval_seconds": 1.5,
    }


def test_aggregate_aligns_missing_metric_with_correct_clusters(tmp_path):
    module = load_aggregate_eval()
    path = tmp_path / "eval_missing.json"
    path.write_text(
        json.dumps(
            {
                "summary": {
                    "task": "fdm",
                    "mode": "teacher_forced",
                    "data_path": "val",
                    "mean_accuracy": 2.0,
                },
                "records": [
                    {"transition_id": "cluster_a", "accuracy": 1.0},
                    {"transition_id": "cluster_b", "latency": 2.0},
                    {"transition_id": "cluster_a", "accuracy": 3.0},
                ],
            }
        )
    )
    row = module.flatten(path, json.loads(path.read_text()))
    module._file_bootstrap_columns(
        row, json.loads(path.read_text()), path, samples=20, seed=1
    )
    assert row["ci_low_accuracy"] == row["ci_high_accuracy"] == 2.0
    assert row["num_clusters_accuracy"] == 1
    groups = module.aggregate_groups([json.loads(path.read_text())], [path], samples=20)
    assert groups[0]["metrics"]["accuracy"]["n"] == 2
    assert groups[0]["metrics"]["accuracy"]["num_clusters"] == 1
