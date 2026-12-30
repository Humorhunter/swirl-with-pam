from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def load_evaluator():
    path = ROOT / "scripts" / "evaluate_trajectory.py"
    spec = importlib.util.spec_from_file_location("evaluate_trajectory_modes_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        if text == "<eoi>":
            return [300]
        return [ord(char) for char in text]

    def decode(self, ids, skip_special_tokens=True):
        special = {0, 1, 2, 300}
        return "".join(
            chr(int(item))
            for item in ids
            if not (skip_special_tokens and int(item) in special)
        )


class RankModel:
    def __call__(self, input_ids, attention_mask, use_cache=False):
        length = input_ids.shape[1]
        logits = torch.zeros(1, length, 128, dtype=torch.float32)
        logits[..., 65] = 5.0
        return SimpleNamespace(logits=logits)


class ActionModel(RankModel):
    def generate(self, input_ids, **kwargs):
        completion = torch.tensor([[65, 32, 32, 65, 2]], dtype=torch.long)
        return torch.cat([input_ids, completion], dim=1)


def make_args(**overrides):
    base = dict(
        mode="plan_ranking",
        task="pam",
        model_path="model",
        pam_model_path=None,
        seed=42,
        image_start_idx=256000,
        image_token_length=2,
        image_token_count=8192,
        gen_len=2,
        max_new_tokens=32,
        temperature=0.0,
        top_p=None,
        top_k=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_plan_ranking_scores_variants_excludes_no_plan_and_ranks_true():
    module = load_evaluator()
    sample = {
        "transition_id": "t0",
        "run_id": "r0",
        "window_start": 0,
        "num_future_frames": 2,
        "pam_prompt_ids": [1, 2],
        "past_actions": ["p"],
        "future_actions": ["A", "A"],
        "split": "val",
    }
    bank = [
        sample,
        {
            "transition_id": "t1",
            "run_id": "r1",
            "future_actions": ["b", "b"],
        },
    ]
    metrics = module._evaluate_plan_ranking_sample(
        sample,
        RankModel(),
        TestTokenizer(),
        torch.device("cpu"),
        bank,
        make_args(),
        2,
        0.0,
    )
    assert metrics["plan_ranking_no_plan_scored"] == 0.0
    assert metrics["plan_ranking_no_plan_excluded"] == 1.0
    assert metrics["plan_no_plan_empty"] == 1.0
    assert metrics["num_scored_plans"] == 7.0
    assert metrics["ranking_accuracy"] >= 0.8
    assert metrics["nll_delta_true_minus_length_matched"] < 0.0
    assert metrics["nll_improvement_length_matched_minus_true"] > 0.0
    assert metrics["true_is_best"] == 1.0


def test_action_eval_reports_nll_generation_format_and_edit_distance():
    module = load_evaluator()
    sample = {
        "transition_id": "t0",
        "run_id": "r0",
        "window_start": 0,
        "num_future_frames": 2,
        "split": "val",
        "pam_prompt_ids": [1, 2],
        "past_actions": ["p"],
        "future_actions": ["A", "A"],
        "future_action_ids": [65, 32, 32, 65],
        "future_action_segments": [[65], [65]],
    }
    args = make_args(mode="action_eval")
    records = module._evaluate_action_sample(
        sample,
        ActionModel(),
        TestTokenizer(),
        torch.device("cpu"),
        args,
        {0, 1, 2, 300},
        2,
        [42],
        0.0,
    )
    assert len(records) == 1
    record = records[0]
    assert record["action_normalized_exact_match"] == 1.0
    assert record["action_format_valid"] == 1.0
    assert record["action_count_match"] == 1.0
    assert record["action_normalized_edit_distance"] == 0.0
    assert record["empty_plan_rate"] == 0.0
    assert record["generation_seed"] == 42.0
    assert record["teacher_nll"] > 0.0
    assert record["teacher_token_accuracy"] >= 0.0


def test_fdm_rollout_records_identity_and_fixed_seed(monkeypatch):
    module = load_evaluator()

    def fake_generate_frames(model, tokenizer, prompt, **kwargs):
        return [[10, 11], [12, 13]]

    monkeypatch.setattr(module, "generate_frames", fake_generate_frames)
    sample = {
        "transition_id": "t0",
        "run_id": "r0",
        "window_start": 0,
        "num_future_frames": 2,
        "split": "val",
        "fdp_prompt_ids": [1, 2],
        "past_actions": ["p"],
        "future_actions": ["A", "A"],
        "num_past_frames": 1,
        "frame_image_ids": [[9, 9], [10, 11], [12, 13]],
        "future_image_ids": [10, 11, 12, 13],
    }
    args = make_args(mode="fdm_rollout", task="fdm", temperature=0.75, top_p=0.96, top_k=4096)
    records = module._evaluate_fdm_sample(
        sample,
        ActionModel(),
        TestTokenizer(),
        torch.device("cpu"),
        args,
        {0, 1, 2, 300},
        300,
        "true",
        None,
        None,
        None,
        None,
        None,
        [42],
        0.0,
    )
    assert len(records) == 1
    record = records[0]
    assert record["image_token_accuracy"] == 1.0
    assert record["plan_mode"] == "true"
    assert record["plan_actions"] == ["A", "A"]
    assert record["generation_seed"] == 42.0
    assert record["torch_seed"] == float(
        module._generation_seed(42, "t0")
    )
    assert record["window_start"] == 0
    assert record["horizon"] == 2

def test_load_lpips_uses_explicit_hub_checkpoint(tmp_path, monkeypatch):
    module = load_evaluator()
    checkpoint = (
        tmp_path
        / "cache"
        / "torch"
        / "hub"
        / "checkpoints"
        / "alexnet-owt-7be5be79.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    hub_dirs = []
    monkeypatch.setattr(module.torch.hub, "set_dir", hub_dirs.append)

    class FakeLPIPS:
        def eval(self):
            return self

    fake_lpips = SimpleNamespace(
        LPIPS=lambda **kwargs: FakeLPIPS(),
    )
    monkeypatch.setitem(sys.modules, "lpips", fake_lpips)
    model = module._load_lpips(True, str(checkpoint))
    assert isinstance(model, FakeLPIPS)
    assert hub_dirs == [str(checkpoint.parent.parent.resolve())]
