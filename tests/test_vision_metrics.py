from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.trajectory.vision_metrics import (
    evaluate_decoded_frames,
    image_mse,
    image_psnr,
    image_ssim,
)


def test_identical_images_have_perfect_metrics():
    image = Image.new("RGB", (8, 8), (120, 80, 40))
    assert image_mse(image, image) == 0.0
    assert image_psnr(image, image) == 100.0
    assert image_ssim(image, image) == 1.0


def test_decoded_metrics_report_pairs():
    target = Image.new("RGB", (8, 8), (0, 0, 0))
    predicted = Image.new("RGB", (8, 8), (255, 255, 255))
    metrics = evaluate_decoded_frames([predicted], [target])
    assert metrics["decoded_frames"] == 1
    assert metrics["pixel_mse"] == 1.0
    assert metrics["psnr"] == 0.0
    assert 0.0 <= metrics["ssim"] <= 1.0
