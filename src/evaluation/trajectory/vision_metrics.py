"""Optional pixel-space metrics for decoded trajectory frames."""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
from PIL import Image

try:
    from scipy.ndimage import gaussian_filter
except ImportError:  # pragma: no cover - scipy is optional at runtime
    gaussian_filter = None


def _to_rgb_array(image: Image.Image, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    image = image.convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def image_mse(predicted: Image.Image, target: Image.Image) -> float:
    target_array = _to_rgb_array(target)
    predicted_array = _to_rgb_array(predicted, target.size)
    return float(np.mean((predicted_array - target_array) ** 2))


def image_psnr(predicted: Image.Image, target: Image.Image) -> float:
    mse = image_mse(predicted, target)
    if mse <= 0.0:
        return 100.0
    return float(min(100.0, 10.0 * np.log10(1.0 / mse)))


def image_ssim(predicted: Image.Image, target: Image.Image) -> float:
    target_array = _to_rgb_array(target)
    predicted_array = _to_rgb_array(predicted, target.size)
    if target_array.shape != predicted_array.shape:
        return 0.0

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    values = []
    for channel in range(target_array.shape[2]):
        x = predicted_array[..., channel]
        y = target_array[..., channel]
        if gaussian_filter is not None:
            mu_x = gaussian_filter(x, sigma=1.5)
            mu_y = gaussian_filter(y, sigma=1.5)
            sigma_x = gaussian_filter(x * x, sigma=1.5) - mu_x ** 2
            sigma_y = gaussian_filter(y * y, sigma=1.5) - mu_y ** 2
            sigma_xy = gaussian_filter(x * y, sigma=1.5) - mu_x * mu_y
        else:
            mu_x = x.mean()
            mu_y = y.mean()
            sigma_x = ((x - mu_x) ** 2).mean()
            sigma_y = ((y - mu_y) ** 2).mean()
            sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
        values.append(np.mean(numerator / np.maximum(denominator, 1e-8)))
    return float(np.mean(values))


def evaluate_decoded_frames(
    predicted_images: Iterable[Image.Image],
    target_images: Iterable[Image.Image],
) -> dict:
    pairs = [
        (predicted, target)
        for predicted, target in zip(predicted_images, target_images)
        if predicted is not None and target is not None
    ]
    if not pairs:
        return {}
    return {
        "pixel_mse": float(np.mean([image_mse(p, t) for p, t in pairs])),
        "psnr": float(np.mean([image_psnr(p, t) for p, t in pairs])),
        "ssim": float(np.mean([image_ssim(p, t) for p, t in pairs])),
        "decoded_frames": len(pairs),
    }
