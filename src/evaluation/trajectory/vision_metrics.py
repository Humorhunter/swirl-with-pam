"""Optional pixel-space metrics for decoded trajectory frames."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image

try:
    from scipy.ndimage import binary_dilation, gaussian_filter, label
except ImportError:  # pragma: no cover - scipy is optional at runtime
    binary_dilation = None
    gaussian_filter = None
    label = None

DEFAULT_VALID_REGION = (0, 112, 512, 400)
DEFAULT_COPY_MAE_THRESHOLD = 0.01
DEFAULT_BLANK_STD_THRESHOLD = 0.005
DEFAULT_COLLAPSE_EDGE_RATIO_THRESHOLD = 0.15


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


def _ssim_map(predicted_array: np.ndarray, target_array: np.ndarray) -> Optional[np.ndarray]:
    if predicted_array.shape != target_array.shape or gaussian_filter is None:
        return None
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    maps = []
    for channel in range(target_array.shape[2]):
        x = predicted_array[..., channel]
        y = target_array[..., channel]
        mu_x = gaussian_filter(x, sigma=1.5)
        mu_y = gaussian_filter(y, sigma=1.5)
        sigma_x = gaussian_filter(x * x, sigma=1.5) - mu_x ** 2
        sigma_y = gaussian_filter(y * y, sigma=1.5) - mu_y ** 2
        sigma_xy = gaussian_filter(x * y, sigma=1.5) - mu_x * mu_y
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
        maps.append(numerator / np.maximum(denominator, 1e-8))
    return np.mean(maps, axis=0)


def image_ssim(predicted: Image.Image, target: Image.Image) -> float:
    target_array = _to_rgb_array(target)
    predicted_array = _to_rgb_array(predicted, target.size)
    if target_array.shape != predicted_array.shape:
        return 0.0
    ssim_map = _ssim_map(predicted_array, target_array)
    if ssim_map is not None:
        return float(np.mean(ssim_map))

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    values = []
    for channel in range(target_array.shape[2]):
        x = predicted_array[..., channel]
        y = target_array[..., channel]
        mu_x = x.mean()
        mu_y = y.mean()
        sigma_x = ((x - mu_x) ** 2).mean()
        sigma_y = ((y - mu_y) ** 2).mean()
        sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
        values.append(np.mean(numerator / np.maximum(denominator, 1e-8)))
    return float(np.mean(values))


def _valid_region(shape: tuple[int, int], cfg: Mapping[str, Any]) -> np.ndarray:
    height, width = shape
    valid = np.zeros((height, width), dtype=bool)
    x0, y0, x1, y1 = cfg.get("valid_image_region_xyxy", DEFAULT_VALID_REGION)
    x0 = max(0, min(width, int(x0)))
    x1 = max(x0, min(width, int(x1)))
    y0 = max(0, min(height, int(y0)))
    y1 = max(y0, min(height, int(y1)))
    valid[y0:y1, x0:x1] = True
    return valid


def motion_mask_from_frames(
    source: Image.Image,
    target: Image.Image,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Construct the frozen target-derived motion mask for one frame pair."""
    if cfg.get("threshold") is None:
        raise ValueError("motion mask config needs a frozen threshold")
    target_array = _to_rgb_array(target)
    source_array = _to_rgb_array(source, target.size)
    if target_array.shape != source_array.shape:
        raise ValueError("source and target frames must be aligned")
    height, width = target_array.shape[:2]
    valid = _valid_region((height, width), cfg)
    diff = np.abs(target_array - source_array).mean(axis=-1)
    mask = (diff > float(cfg["threshold"])) & valid
    min_component = int(cfg.get("minimum_component_size", 4))
    if label is not None and mask.any() and min_component > 1:
        labels, count = label(mask)
        if count:
            sizes = np.bincount(labels.ravel())
            keep = sizes >= min_component
            keep[0] = False
            mask = keep[labels]
    radius = int(cfg.get("dilation_radius", 0))
    if radius > 0 and binary_dilation is not None and mask.any():
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        structure = xx * xx + yy * yy <= radius * radius
        mask = binary_dilation(mask, structure=structure) & valid
    density = float(mask.sum() / max(int(valid.sum()), 1))
    return mask, {
        "density": density,
        "empty": not bool(mask.any()),
        "valid_pixels": int(valid.sum()),
    }


def _region_mean(values: np.ndarray, region: np.ndarray) -> Optional[float]:
    if not region.any():
        return None
    return float(np.mean(values[region]))


def _psnr_from_mse(mse: float) -> float:
    return float(min(100.0, -10.0 * np.log10(max(mse, 1e-10))))


def _mean_optional(values: Sequence[Optional[float]]) -> Optional[float]:
    finite = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not finite:
        return None
    return float(np.mean(finite))


def _lpips_region_value(
    lpips_model,
    predicted_array: np.ndarray,
    target_array: np.ndarray,
    region: np.ndarray,
) -> Optional[float]:
    if lpips_model is None:
        return None
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    device = next(lpips_model.parameters()).device
    with torch.no_grad():
        pred = (
            torch.from_numpy(predicted_array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
            * 2.0
            - 1.0
        )
        target = (
            torch.from_numpy(target_array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
            * 2.0
            - 1.0
        )
        value = lpips_model(pred, target)
    if value.ndim == 4:
        score_map = value[0].mean(dim=0).detach().float().cpu().numpy()
        if score_map.shape != region.shape:
            score_map_img = Image.fromarray(score_map.astype(np.float32), mode="F")
            score_map = np.asarray(
                score_map_img.resize(
                    (region.shape[1], region.shape[0]), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
        if not region.any():
            return None
        return float(score_map[region].mean())
    scalar = float(value.reshape(-1)[0].detach().cpu())
    return scalar if region.any() else None


def _edge_strength(array: np.ndarray, valid: np.ndarray) -> float:
    ys, xs = np.where(valid)
    if ys.size == 0 or xs.size == 0:
        return 0.0
    crop = array[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        crop = array
    gray = crop.mean(axis=-1)
    vertical = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    horizontal = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    return float((vertical + horizontal) / 2.0)


def evaluate_decoded_frames(
    predicted_images: Iterable[Image.Image],
    target_images: Iterable[Image.Image],
    *,
    source_images: Optional[Iterable[Image.Image]] = None,
    motion_cfg: Optional[Mapping[str, Any]] = None,
    lpips_model=None,
) -> dict:
    pairs = [
        (index, predicted, target)
        for index, (predicted, target) in enumerate(
            zip(predicted_images, target_images)
        )
        if predicted is not None and target is not None
    ]
    if not pairs:
        return {}
    sources = list(source_images) if source_images is not None else []
    result: Dict[str, Any] = {
        "pixel_mse": float(np.mean([image_mse(p, t) for _, p, t in pairs])),
        "psnr": float(np.mean([image_psnr(p, t) for _, p, t in pairs])),
        "ssim": float(np.mean([image_ssim(p, t) for _, p, t in pairs])),
        "decoded_frames": len(pairs),
    }

    global_psnr, global_ssim = [], []
    motion_psnr, motion_ssim = [], []
    background_psnr, background_ssim = [], []
    global_lpips, motion_lpips, background_lpips = [], [], []
    source_copy_similarity = []
    source_copy_flags = []
    blank_flags = []
    edge_ratios = []
    collapse_flags = []
    empty_masks = 0
    mask_count = 0
    blank_threshold = float(
        (motion_cfg or {}).get("blank_std_threshold", DEFAULT_BLANK_STD_THRESHOLD)
    )
    copy_threshold = float(
        (motion_cfg or {}).get("copy_mae_threshold", DEFAULT_COPY_MAE_THRESHOLD)
    )
    collapse_edge_threshold = float(
        (motion_cfg or {}).get(
            "collapse_edge_ratio_threshold", DEFAULT_COLLAPSE_EDGE_RATIO_THRESHOLD
        )
    )
    for index, predicted, target in pairs:
        target_array = _to_rgb_array(target)
        predicted_array = _to_rgb_array(predicted, target.size)
        if predicted_array.shape != target_array.shape or not np.isfinite(predicted_array).all():
            continue
        height, width = target_array.shape[:2]
        valid = _valid_region((height, width), motion_cfg or {})
        error = np.mean((predicted_array - target_array) ** 2, axis=-1)
        global_psnr.append(_psnr_from_mse(float(error[valid].mean())))
        ssim_map = _ssim_map(predicted_array, target_array)
        if ssim_map is not None:
            global_ssim.append(float(ssim_map[valid].mean()))
        else:
            global_ssim.append(image_ssim(predicted, target))

        source = sources[index] if index < len(sources) else None
        if source is not None:
            source_array = _to_rgb_array(source, target.size)
            mae = float(np.abs(predicted_array - source_array)[valid].mean())
            source_copy_similarity.append(1.0 - mae)
            source_copy_flags.append(float(mae < copy_threshold))
        is_blank = float(predicted_array[valid].std() < blank_threshold)
        blank_flags.append(is_blank)
        if source is not None:
            source_array = _to_rgb_array(source, target.size)
            reference_edge = min(
                _edge_strength(source_array, valid),
                _edge_strength(target_array, valid),
            )
            edge_ratio = _edge_strength(predicted_array, valid) / max(
                reference_edge, 1e-6
            )
            edge_ratios.append(edge_ratio)
            collapse_flags.append(
                float(edge_ratio < collapse_edge_threshold or is_blank)
            )
        else:
            collapse_flags.append(is_blank)

        global_lpips.append(
            _lpips_region_value(lpips_model, predicted_array, target_array, valid)
        )
        if motion_cfg is not None and source is not None:
            mask, mask_meta = motion_mask_from_frames(source, target, motion_cfg)
            mask_count += 1
            if mask_meta["empty"]:
                empty_masks += 1
                motion_psnr.append(None)
                motion_ssim.append(None)
            else:
                motion_psnr.append(
                    _psnr_from_mse(float(error[mask].mean()))
                )
                motion_ssim.append(
                    float(ssim_map[mask].mean()) if ssim_map is not None else None
                )
            background = valid & ~mask
            if background.any():
                background_psnr.append(
                    _psnr_from_mse(float(error[background].mean()))
                )
                background_ssim.append(
                    float(ssim_map[background].mean()) if ssim_map is not None else None
                )
            else:
                background_psnr.append(None)
                background_ssim.append(None)
            motion_lpips.append(
                _lpips_region_value(
                    lpips_model, predicted_array, target_array, mask
                )
                if not mask_meta["empty"]
                else None
            )
            background_lpips.append(
                _lpips_region_value(
                    lpips_model, predicted_array, target_array, background
                )
                if background.any()
                else None
            )

    if global_psnr:
        result["global_psnr"] = _mean_optional(global_psnr)
        result["global_ssim"] = _mean_optional(global_ssim)
        result["global_lpips"] = _mean_optional(global_lpips)
        result["valid_image_rate"] = 1.0
        result["blank_corrupt_rate"] = _mean_optional(blank_flags)
        result["collapse_screen_failure_rate"] = _mean_optional(collapse_flags)
        result["edge_ratio_to_reference"] = _mean_optional(edge_ratios)
    if source_copy_similarity:
        result["source_copy_similarity"] = _mean_optional(source_copy_similarity)
        result["source_copy_rate"] = _mean_optional(source_copy_flags)
    if mask_count:
        result["motion_psnr"] = _mean_optional(motion_psnr)
        result["motion_ssim"] = _mean_optional(motion_ssim)
        result["motion_lpips"] = _mean_optional(motion_lpips)
        result["background_psnr"] = _mean_optional(background_psnr)
        result["background_ssim"] = _mean_optional(background_ssim)
        result["background_lpips"] = _mean_optional(background_lpips)
        result["empty_motion_mask_rate"] = float(empty_masks / mask_count)
        result["motion_metric_coverage"] = float(
            sum(v is not None for v in motion_psnr) / mask_count
        )
    return result
