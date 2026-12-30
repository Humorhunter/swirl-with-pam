from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for path in (SCRIPTS, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_sft_module():
    spec = importlib.util.spec_from_file_location(
        "sft_trajectory_under_test", SCRIPTS / "sft_trajectory.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sft_defaults_no_truncation_and_partial_flush(tmp_path):
    module = load_sft_module()
    old_argv = sys.argv
    try:
        sys.argv = ["sft_trajectory.py", "--data_path", str(tmp_path / "data")]
        args = module.parse_args()
    finally:
        sys.argv = old_argv
    assert args.max_length == 8192
    assert args.max_steps is None

    batch = {
        "input_ids": torch.zeros((1, 8193), dtype=torch.long),
        "labels": torch.zeros((1, 8193), dtype=torch.long),
        "attention_mask": torch.ones((1, 8193), dtype=torch.long),
    }
    with pytest.raises(ValueError, match="refusing silent truncation"):
        module.validate_batch_length(batch, 8192)

    single_rank = module.accumulation_schedule(10, 4, drop_partial=False)
    assert single_rank["optimizer_steps"] == 3
    assert single_rank["flushed_partial"] == 2
    assert single_rank["micro_limit"] == 10
    multi_rank_drop = module.accumulation_schedule(5, 4, drop_partial=True)
    assert multi_rank_drop["optimizer_steps"] == 1
    assert multi_rank_drop["flushed_partial"] == 0
    assert multi_rank_drop["micro_limit"] == 4

    output_dir = tmp_path / "sft"
    (output_dir / "checkpoint-8").mkdir(parents=True)
    (output_dir / "final").mkdir(parents=True)
    removed = module.cleanup_checkpoint_dirs(str(output_dir))
    assert len(removed) == 1
    assert not (output_dir / "checkpoint-8").exists()
    assert (output_dir / "final").exists()


def test_sft_loader_normalizes_train_hf_dataset_to_official_val(tmp_path):
    from datasets import Dataset

    module = load_sft_module()
    root = tmp_path / "tokenized" / "trajectory_sft_fdm"
    train = Dataset.from_dict({"input_ids": [[1], [2]], "labels": [[1], [2]]})
    val = Dataset.from_dict({"input_ids": [[3]], "labels": [[3]]})
    train.save_to_disk(str(root / "train" / "hf_dataset"))
    val.save_to_disk(str(root / "val" / "hf_dataset"))

    train_ds, val_ds = module.load_train_val(
        str(root / "train" / "hf_dataset"), None, 42, False
    )
    assert train_ds["input_ids"] == [[1], [2]]
    assert val_ds["input_ids"] == [[3]]


def test_three_body_arm_phase_reward_mapping_and_role_checks(tmp_path, monkeypatch):
    from grpo import three_body_train as module

    assert module.arm_phases("two_body") == ("fdm", "idm")
    assert module.phase_reward_specs("two_body", "fdm") == [("idp", 1.0)]
    assert module.phase_reward_specs("two_body", "idm") == [("fdp", 1.0)]
    with pytest.raises(ValueError, match="not in arm"):
        module.phase_reward_specs("two_body", "pam")
    assert module.phase_reward_specs("no_pam_reward", "fdm") == [("idp", 1.0)]
    assert module.phase_reward_specs("no_pam_reward", "idm") == [("fdp", 1.0)]
    assert module.phase_reward_specs("no_pam_reward", "pam") == [
        ("fdm_action", 1.0),
        ("idp", 0.25),
    ]
    assert module.phase_reward_specs("full", "fdm") == [
        ("idp", 1.0),
        ("pam", 1.0),
    ]
    assert module.phase_reward_specs("full", "idm") == [
        ("fdp", 1.0),
        ("pam", 1.0),
    ]

    def role_dir(name, content):
        path = tmp_path / name
        path.mkdir()
        (path / "model.bin").write_bytes(content)
        return str(path)

    fdm = role_dir("fdm_sft", b"fdm-weights")
    idm = role_dir("idm_sft", b"idm-weights")
    pam = role_dir("pam_sft", b"pam-weights")

    config = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=idm,
        pam_checkpoint=pam,
        arm="full",
    )
    audit = module.validate_role_initialization(config)
    assert audit["required_roles"] == ["fdm", "idm", "pam"]
    assert audit["fingerprints"]["fdm"] != audit["fingerprints"]["idm"]

    duplicate = role_dir("duplicate", b"fdm-weights")
    bad = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=duplicate,
        pam_checkpoint=pam,
        arm="full",
    )
    with pytest.raises(ValueError, match="identical fingerprint"):
        module.validate_role_initialization(bad)

    same_path = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=fdm,
        pam_checkpoint=pam,
        arm="no_pam_reward",
    )
    with pytest.raises(ValueError, match="paths.*identical"):
        module.validate_role_initialization(same_path)

    with pytest.raises(ValueError, match="reward checkpoint equals policy"):
        module.validate_phase_checkpoints(fdm, [fdm])

    loaded = []

    class FakeReward:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            loaded.append(kwargs)

    monkeypatch.setattr(module, "IDPRewardModule", FakeReward)
    monkeypatch.setattr(module, "FDPRewardModule", FakeReward)
    monkeypatch.setattr(module, "PAMRewardModule", FakeReward)
    monkeypatch.setattr(module, "FDMActionRewardModule", FakeReward)

    two_body = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=idm,
        pam_checkpoint=pam,
        arm="two_body",
    )
    modules, specs, checked = module.build_reward_modules(
        two_body, "fdm", object(), torch.device("cpu")
    )
    assert [spec[0] for spec in specs] == ["idp"]
    assert len(modules) == 1
    assert checked["reward_paths"] == [
        module.os.path.realpath(module.os.path.abspath(idm))
    ]
    assert all("pam_sft" not in item["model_path"] for item in loaded)

    loaded.clear()
    _, full_specs, _ = module.build_reward_modules(
        config, "fdm", object(), torch.device("cpu")
    )
    assert [spec[0] for spec in full_specs] == ["idp", "pam"]
    assert len(loaded) == 2
    assert any("pam_sft" in item["model_path"] for item in loaded)

    locked = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=idm,
        pam_checkpoint=pam,
        arm="no_pam_reward",
        phases="fdm,idm,pam",
        phase_reward_weights=json.dumps(module.ARM_PHASE_REWARDS["no_pam_reward"]),
        retention_policy="final_only",
    )
    module.validate_locked_protocol(locked)
    wrong_weights = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=idm,
        pam_checkpoint=pam,
        arm="no_pam_reward",
        phase_reward_weights=json.dumps(module.ARM_PHASE_REWARDS["full"]),
    )
    with pytest.raises(ValueError, match="do not match locked arm"):
        module.validate_locked_protocol(wrong_weights)
    wrong_phases = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=idm,
        pam_checkpoint=pam,
        arm="two_body",
        phases="fdm,idm,pam",
    )
    with pytest.raises(ValueError, match="does not match locked arm"):
        module.validate_locked_protocol(wrong_phases)
    wrong_retention = module.ThreeBodyConfig(
        base_model_path=fdm,
        fdm_checkpoint=fdm,
        idm_checkpoint=idm,
        pam_checkpoint=pam,
        arm="full",
        retention_policy="all",
    )
    with pytest.raises(ValueError, match="retention policy"):
        module.validate_locked_protocol(wrong_retention)


def test_three_body_cleanup_previous_iteration_checkpoint(tmp_path):
    from grpo import three_body_train as module

    for relative in (
        "fdm_iter0/final",
        "fdm_iter1/final",
        "idm_iter0/final",
    ):
        path = tmp_path / relative
        path.mkdir(parents=True)
        (path / "weights.bin").write_bytes(b"x")

    assert module.cleanup_previous_iteration_checkpoint(tmp_path, "fdm", 0) is None
    assert module.cleanup_previous_iteration_checkpoint(tmp_path, "pam", 1) is None
    removed = module.cleanup_previous_iteration_checkpoint(tmp_path, "fdm", 1)
    assert removed == str(tmp_path / "fdm_iter0")
    assert not (tmp_path / "fdm_iter0").exists()
    assert (tmp_path / "fdm_iter1" / "final").exists()
    assert (tmp_path / "idm_iter0" / "final").exists()


def test_contrastive_pair_sampler_preserves_adjacent_pos_neg_pairs():
    class DummyDataset:
        column_names = ["is_negative"]

        def __init__(self, flags):
            self.is_negative = flags

        def __len__(self):
            return len(self.is_negative)

        def __getitem__(self, key):
            if key == "is_negative":
                return self.is_negative
            raise KeyError(key)

    module = load_sft_module()
    sampler = module.PairSequenceSampler(8, seed=7)
    order = list(sampler)
    assert len(order) == 8
    assert sorted(order) == list(range(8))
    for index in range(0, 8, 2):
        assert order[index] % 2 == 0
        assert order[index + 1] == order[index] + 1

    good = DummyDataset([0, 1, 0, 1])
    module.validate_contrastive_dataset(good)
    bad = DummyDataset([0, 0, 1, 1])
    with pytest.raises(ValueError, match="ordered"):
        module.validate_contrastive_dataset(bad)


def test_triplet_sampler_validation_and_ordinal_loss():
    class DummyTripletDataset:
        column_names = ["group_role"]

        def __init__(self, roles):
            self.group_role = roles

        def __len__(self):
            return len(self.group_role)

        def __getitem__(self, key):
            if key == "group_role":
                return self.group_role
            raise KeyError(key)

    module = load_sft_module()
    sampler = module.GroupSequenceSampler(12, group_size=3, seed=7)
    order = list(sampler)
    assert len(order) == 12
    assert sorted(order) == list(range(12))
    for index in range(0, 12, 3):
        assert order[index : index + 3] == [
            order[index],
            order[index] + 1,
            order[index] + 2,
        ]
        assert order[index] % 3 == 0

    good = DummyTripletDataset([0, 1, 2, 0, 1, 2])
    module.validate_contrastive_dataset(good)
    bad = DummyTripletDataset([0, 2, 1, 0, 1, 2])
    with pytest.raises(ValueError, match="ordered"):
        module.validate_contrastive_dataset(bad)

    true_ce = torch.tensor(2.0, requires_grad=True)
    loss, log_loss, pending_true, pending_p1 = module.compute_triplet_row_loss(
        true_ce,
        group_role=0,
        pending_true_ce=None,
        pending_perturb1_ce=None,
        contrastive_weight=1.0,
        ordinal_weight=2.0,
        contrastive_margin=0.03,
        ordinal_margin=0.03,
    )
    assert loss is true_ce
    assert log_loss is None
    assert pending_true == pytest.approx(2.0)
    assert pending_p1 is None

    p1_ce = torch.tensor(1.99, requires_grad=True)
    loss, log_loss, pending_true, pending_p1 = module.compute_triplet_row_loss(
        p1_ce,
        group_role=1,
        pending_true_ce=pending_true,
        pending_perturb1_ce=pending_p1,
        contrastive_weight=1.0,
        ordinal_weight=2.0,
        contrastive_margin=0.03,
        ordinal_margin=0.03,
        perturb1_ce_weight=0.5,
    )
    assert loss.item() == pytest.approx(1.035)
    assert log_loss == pytest.approx(3.035)
    assert pending_true == pytest.approx(2.0)
    assert pending_p1 == pytest.approx(1.99)

    p2_ce = torch.tensor(1.95, requires_grad=True)
    loss, log_loss, pending_true, pending_p1 = module.compute_triplet_row_loss(
        p2_ce,
        group_role=2,
        pending_true_ce=pending_true,
        pending_perturb1_ce=pending_p1,
        contrastive_weight=1.0,
        ordinal_weight=2.0,
        contrastive_margin=0.03,
        ordinal_margin=0.03,
        perturb2_ce_weight=0.25,
    )
    assert loss.item() == pytest.approx(0.7075)
    assert log_loss == pytest.approx(2.7075)
    assert pending_true is None
    assert pending_p1 is None

    with pytest.raises(RuntimeError, match="out of order"):
        module.compute_triplet_row_loss(
            p1_ce,
            group_role=1,
            pending_true_ce=None,
            pending_perturb1_ce=None,
            contrastive_weight=1.0,
            ordinal_weight=2.0,
            contrastive_margin=0.03,
            ordinal_margin=0.03,
        )
