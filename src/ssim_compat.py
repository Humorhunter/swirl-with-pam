"""Small dependency-free SSIM fallback used when scikit-image is unavailable."""

from __future__ import annotations

import numpy as np


def _gaussian_kernel(size: int = 7, sigma: float = 1.5) -> np.ndarray:
    radius = size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _filter2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    radius = kernel.shape[0] // 2
    padded = np.pad(image, ((radius, radius), (radius, radius)), mode="reflect")
    out = np.zeros_like(image, dtype=np.float64)
    for dy in range(kernel.shape[0]):
        for dx in range(kernel.shape[1]):
            out += kernel[dy, dx] * padded[dy : dy + image.shape[0], dx : dx + image.shape[1]]
    return out


def structural_similarity(
    image_true: np.ndarray,
    image_test: np.ndarray,
    *,
    data_range: float = 1.0,
    channel_axis: int | None = 2,
    full: bool = False,
):
    true = np.asarray(image_true, dtype=np.float64)
    test = np.asarray(image_test, dtype=np.float64)
    if channel_axis is not None:
        true = np.moveaxis(true, channel_axis, -1)
        test = np.moveaxis(test, channel_axis, -1)
    if true.shape[-1] in (1, 3):
        channels = [true[..., c] for c in range(true.shape[-1])]
        test_channels = [test[..., c] for c in range(test.shape[-1])]
    else:
        channels = [true]
        test_channels = [test]
    kernel = _gaussian_kernel()
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    maps = []
    for a, b in zip(channels, test_channels):
        mu_a = _filter2d(a, kernel)
        mu_b = _filter2d(b, kernel)
        var_a = _filter2d(a * a, kernel) - mu_a * mu_a
        var_b = _filter2d(b * b, kernel) - mu_b * mu_b
        cov = _filter2d(a * b, kernel) - mu_a * mu_b
        ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
            (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
        )
        maps.append(ssim_map)
    ssim_map = np.stack(maps, axis=-1)
    if channel_axis is not None:
        ssim_map = np.moveaxis(ssim_map, -1, channel_axis)
    score = float(ssim_map.mean()) if ssim_map.shape[-1] > 1 else float(ssim_map.mean())
    if full:
        return score, ssim_map
    return score
