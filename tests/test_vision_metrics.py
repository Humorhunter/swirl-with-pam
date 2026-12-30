from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.trajectory.vision_metrics import (
    evaluate_decoded_frames,
    motion_mask_from_frames,
)


CFG = {
    "threshold": 0.1,
    "dilation_radius": 0,
    "minimum_component_size": 1,
    "valid_image_region_xyxy": [0, 0, 8, 8],
}


def solid(color):
    return Image.fromarray(np.full((8, 8, 3), color, dtype=np.uint8))


def changed_target():
    array = np.zeros((8, 8, 3), dtype=np.uint8)
    array[:, 4:] = 255
    return Image.fromarray(array)


def test_motion_mask_and_region_metrics_are_computed():
    source = solid(0)
    target = changed_target()
    mask, meta = motion_mask_from_frames(source, target, CFG)
    assert mask.shape == (8, 8)
    assert mask[:, 4:].all()
    assert not mask[:, :4].any()
    assert meta["empty"] is False
    assert meta["density"] == 0.5

    metrics = evaluate_decoded_frames([target], [target], source_images=[source], motion_cfg=CFG)
    assert metrics["global_psnr"] == 100.0
    assert metrics["motion_psnr"] == 100.0
    assert metrics["background_psnr"] == 100.0
    assert metrics["motion_metric_coverage"] == 1.0
    assert metrics["empty_motion_mask_rate"] == 0.0
    assert metrics["source_copy_rate"] == 0.0


def test_empty_motion_mask_yields_none_motion_metrics():
    source = solid(0)
    target = solid(0)
    mask, meta = motion_mask_from_frames(source, target, CFG)
    assert not mask.any()
    assert meta["empty"] is True
    metrics = evaluate_decoded_frames(
        [source], [target], source_images=[source], motion_cfg=CFG
    )
    assert metrics["motion_psnr"] is None
    assert metrics["motion_ssim"] is None
    assert metrics["empty_motion_mask_rate"] == 1.0
    assert metrics["motion_metric_coverage"] == 0.0
    assert metrics["source_copy_rate"] == 1.0


def test_lpips_spatial_weighting_uses_region_mask():
    class FakeLPIPS(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, a, b):
            return ((a - b) ** 2).mean(dim=1, keepdim=True)

    source = solid(0)
    target = changed_target()
    model = FakeLPIPS()
    identical = evaluate_decoded_frames(
        [target], [target], source_images=[source], motion_cfg=CFG, lpips_model=model
    )
    assert identical["global_lpips"] == 0.0
    assert identical["motion_lpips"] == 0.0
    assert identical["background_lpips"] == 0.0

    predicted = solid(0)
    different = evaluate_decoded_frames(
        [predicted], [target], source_images=[source], motion_cfg=CFG, lpips_model=model
    )
    assert different["global_lpips"] > 0.0
    assert different["motion_lpips"] > 0.0
    assert different["background_lpips"] == 0.0
