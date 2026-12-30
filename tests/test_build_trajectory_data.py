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

from data.trajectory_windows import TrajectoryWindow


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text):
        # One id per character is enough; special tokens are handled below.
        return SimpleNamespace(input_ids=[10 + (ord(c) % 50) for c in text])

    def encode(self, text, add_special_tokens=False):
        if text == "<eoi>":
            return [777]
        if text == "<eos>":
            return [2]
        return [10 + (ord(c) % 50) for c in text]


def load_module():
    path = ROOT / "scripts" / "build_trajectory_data.py"
    spec = importlib.util.spec_from_file_location("build_trajectory_data_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_window():
    return TrajectoryWindow(
        run_id="run0",
        window_start=0,
        split="train",
        context_len=3,
        gen_len=2,
        transition_ids=("t0", "t1", "t2", "t3", "t4"),
        past_obs_frames=(0, 1, 2, 3),
        future_obs_frames=(4, 5),
        past_actions=("a0", "a1", "a2"),
        future_actions=("a3", "a4"),
    )


def test_task_samples_use_aligned_future_frames_and_actions():
    module = load_module()
    frames = {i: torch.tensor([1000 + i, 2000 + i]) for i in range(6)}

    built = module.build_task_samples(
        make_window(), lambda run_id, frame: frames[frame], FakeTokenizer()
    )

    fdm = built["trajectory_fdm"]
    idm = built["trajectory_idm"]
    pam = built["trajectory_pam"]

    assert fdm is not None
    assert idm is not None
    assert pam is not None

    # FDM target must be O_4, O_5, never O_3 (which is context).
    assert fdm["future_image_ids"] == [
        1004, 2004, 777,
        1005, 2005, 777,
    ]
    assert fdm["frame_image_ids"][3] == [1003, 2003]
    assert fdm["source_image_ids"] == [1003, 2003]
    assert fdm["target_image_ids"] == [1004, 2004]

    # IDM target is A_3, A_4; both bridge observed adjacent frames.
    assert idm["future_action_ids"] == pam["future_action_ids"]
    assert idm["frame_image_ids"] == [[1000 + i, 2000 + i] for i in range(6)]
    assert pam["reward_prompt_ids"] == idm["idp_prompt_ids"]
    assert len(fdm["future_action_segments"]) == 2
    assert fdm["future_action_segments"][0] == FakeTokenizer().encode("a3")
    assert fdm["future_action_segments"][1] == FakeTokenizer().encode("a4")


def test_save_task_roundtrip_nested_image_lists(tmp_path):
    module = load_module()
    frames = {i: torch.tensor([1000 + i, 2000 + i]) for i in range(6)}
    built = module.build_task_samples(
        make_window(), lambda run_id, frame: frames[frame], FakeTokenizer()
    )

    module._save_task(tmp_path, "trajectory_fdm", [built["trajectory_fdm"]])

    from datasets import load_from_disk

    ds = load_from_disk(str(tmp_path / "tokenized/trajectory_fdm/train/hf_dataset"))
    assert len(ds) == 1
    assert list(ds[0]["future_image_ids"]) == [1004, 2004, 777, 1005, 2005, 777]
    assert [list(x) for x in ds[0]["frame_image_ids"]] == [
        [1000 + i, 2000 + i] for i in range(6)
    ]


def test_build_task_samples_records_provenance_and_frame_paths():
    module = load_module()
    frames = {i: torch.tensor([1000 + i, 2000 + i]) for i in range(6)}
    paths = {
        ("run0", i): f"/shared/frames/dominoes/run0/{i:04d}.png" for i in range(6)
    }
    built = module.build_task_samples(
        make_window(),
        lambda run_id, frame: frames[frame],
        FakeTokenizer(),
        frame_paths=paths,
    )
    fdm = built["trajectory_fdm"]
    assert fdm["transition_ids"] == ["t0", "t1", "t2", "t3", "t4"]
    assert fdm["past_frame_indices"] == [0, 1, 2, 3]
    assert fdm["future_frame_indices"] == [4, 5]
    assert fdm["past_frame_paths"] == [paths[("run0", i)] for i in range(4)]
    assert fdm["future_frame_paths"] == [paths[("run0", 4)], paths[("run0", 5)]]
    assert built["trajectory_pam"]["transition_ids"] == fdm["transition_ids"]
