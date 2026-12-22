from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, **overrides):
    data = tmp_path / "data"
    model = tmp_path / "model"
    data.mkdir(exist_ok=True)
    model.mkdir(exist_ok=True)
    config = {
        "name": "preflight_unit",
        "defaults": {
            "dataset_root": str(data),
            "model_path": str(model),
            "output_root": str(tmp_path / "outputs"),
            "python": sys.executable,
            "context_len": 3,
            "gen_len": 2,
        },
        "rounds": [
            [
                {
                    "name": "sft",
                    "type": "sft",
                    "model_path": "initial",
                    "data_path": str(data),
                },
                {
                    "name": "eval_sft",
                    "type": "eval",
                    "task": "fdm",
                    "model_path": {"source": "stage", "name": "sft"},
                    "data_path": str(data),
                },
            ]
        ],
    }
    config.update(overrides)
    return config


def test_preflight_accepts_ready_config_and_writes_report(tmp_path):
    from experiment_pipeline.preflight import preflight_pipeline

    report = preflight_pipeline(_config(tmp_path), ROOT)
    assert report["ready"] is True
    assert report["errors"] == []
    assert report["stage_count"] == 2
    assert all(item["ok"] for item in report["stages"])


def test_preflight_detects_missing_paths_but_can_skip_them(tmp_path):
    from experiment_pipeline.preflight import preflight_pipeline

    config = _config(tmp_path)
    config["defaults"]["model_path"] = str(tmp_path / "missing-model")
    full = preflight_pipeline(config, ROOT)
    assert full["ready"] is False
    assert any("model_path" in error for error in full["errors"])
    config_only = preflight_pipeline(config, ROOT, check_paths=False)
    assert config_only["ready"] is True


def test_preflight_rejects_forward_or_unknown_stage_reference(tmp_path):
    from experiment_pipeline.preflight import preflight_pipeline

    config = _config(tmp_path)
    config["rounds"][0][0]["model_path"] = {"source": "stage", "name": "eval_sft"}
    forward = preflight_pipeline(config, ROOT, check_paths=False)
    assert forward["ready"] is False
    assert any("earlier stage" in error for error in forward["errors"])

    config = _config(tmp_path)
    config["rounds"][0][1]["model_path"] = {"source": "stage", "name": "does_not_exist"}
    unknown = preflight_pipeline(config, ROOT, check_paths=False)
    assert unknown["ready"] is False
    assert any("unknown stage" in error for error in unknown["errors"])


def test_preflight_blocks_test_split_and_unknown_aggregate_input(tmp_path):
    from experiment_pipeline.preflight import preflight_pipeline

    config = _config(tmp_path)
    config["rounds"][0][1]["data_path"] = str(tmp_path / "id_test" / "hf_dataset")
    blocked = preflight_pipeline(config, ROOT, check_paths=False)
    assert blocked["ready"] is False
    assert any("--allow-test" in error for error in blocked["errors"])
    allowed = preflight_pipeline(config, ROOT, check_paths=False, allow_test=True)
    assert allowed["ready"] is True

    config = _config(tmp_path)
    config["rounds"][0].append(
        {"name": "agg", "type": "aggregate", "inputs": ["missing_eval"]}
    )
    bad = preflight_pipeline(config, ROOT, check_paths=False)
    assert bad["ready"] is False
    assert any("aggregate input" in error for error in bad["errors"])


def test_preflight_cli_returns_ready_and_not_ready_codes(tmp_path):
    import importlib.util
    import json

    path = ROOT / "scripts" / "run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_experiment_preflight_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    config = _config(tmp_path)
    config_path = tmp_path / "config.json"
    report_path = tmp_path / "report.json"
    config_path.write_text(json.dumps(config))
    code = module.main(
        [
            "--config",
            str(config_path),
            "--preflight",
            "--skip-path-checks",
            "--preflight-json",
            str(report_path),
        ]
    )
    assert code == 0
    assert json.loads(report_path.read_text())["ready"] is True

    config["defaults"]["model_path"] = str(tmp_path / "missing-model")
    config_path.write_text(json.dumps(config))
    code = module.main(
        ["--config", str(config_path), "--preflight", "--preflight-json", str(report_path)]
    )
    assert code == 2
    assert json.loads(report_path.read_text())["ready"] is False
