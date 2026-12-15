from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_eval.py"
    spec = importlib.util.spec_from_file_location("aggregate_eval_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_flatten_and_seed_inference(tmp_path):
    module = load_module()
    path = tmp_path / "fdm_id_test_seed7.json"
    payload = {"summary": {"task": "fdm", "num_samples": 2}}

    row = module.flatten(path, payload)

    assert row["task"] == "fdm"
    assert row["num_samples"] == 2
    assert row["seed"] == 7
    assert row["source"] == str(path)


def test_aggregate_writes_one_row_per_input(tmp_path):
    module = load_module()
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"summary": {"task": "idm", "num_samples": 1}}))
    b.write_text(json.dumps({"summary": {"task": "pam", "num_samples": 2}}))

    rows = [module.flatten(a, json.loads(a.read_text())), module.flatten(b, json.loads(b.read_text()))]

    assert [r["task"] for r in rows] == ["idm", "pam"]
    assert rows[0]["seed"] == ""
