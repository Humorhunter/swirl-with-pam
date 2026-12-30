from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_merger():
    path = ROOT / "scripts" / "merge_eval_shards.py"
    spec = importlib.util.spec_from_file_location("merge_eval_shards_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_shard(base: Path, index: int, record: dict, protocol: dict) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    shard = base / f"shard{index}.json"
    shard.write_text(json.dumps({"summary": {"num_samples": 1}, "records": [record]}))
    shard.with_name(f"shard{index}.protocol.json").write_text(
        json.dumps({**protocol, "data_path": str(base / f"shard{index}")})
    )
    return shard


def test_merge_eval_shards_recomputes_summary_and_rejects_duplicate(tmp_path):
    merger = load_merger()
    protocol = {
        "task": "pam",
        "mode": "plan_ranking",
        "requested_mode": "plan_ranking",
        "plan_mode": None,
        "model_path": "model",
        "pam_model_path": None,
        "generation_seeds": [42, 43],
        "generation_temperature": 0.75,
        "top_p": 0.96,
        "top_k": 4096,
        "lpips_available": False,
        "require_lpips": False,
        "motion_mask_config": "config",
        "vq_vae_config_path": None,
        "vq_vae_checkpoint_path": None,
    }
    records = [
        {
            "transition_id": "t0",
            "mode": "plan_ranking",
            "task": "pam",
            "model_path": "model",
            "generation_seed": None,
            "torch_seed": None,
            "plan_mode": "all",
            "plan_variant": "all",
            "true_nll": 1.0,
        },
        {
            "transition_id": "t1",
            "mode": "plan_ranking",
            "task": "pam",
            "model_path": "model",
            "generation_seed": None,
            "torch_seed": None,
            "plan_mode": "all",
            "plan_variant": "all",
            "true_nll": 3.0,
        },
    ]
    paths = [write_shard(tmp_path, index, record, protocol) for index, record in enumerate(records)]
    summary, merged = merger.merge_payloads(paths, data_path="/full/val")
    assert summary["num_samples"] == 2
    assert summary["mean_true_nll"] == 2.0
    assert summary["data_path"] == "/full/val"
    assert len(merged["records"]) == 2

    duplicate = write_shard(tmp_path / "dup", 0, records[0], protocol)
    try:
        merger.merge_payloads([paths[0], duplicate])
    except ValueError as exc:
        assert "duplicate evaluation record" in str(exc)
    else:
        raise AssertionError("duplicate records should be rejected")
