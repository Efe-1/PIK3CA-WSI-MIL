"""Tissue / background (glass) detection: the slide tissue mask and the tissue fraction of a patch."""

from __future__ import annotations

import numpy as np


def _rgb_array(image) -> np.ndarray:
    """Return an ``(H, W, 3)`` uint8 array for a PIL image or array."""
    if isinstance(image, np.ndarray):
        array = image
    else:
        try:
            array = np.asarray(image.convert("RGB"))
        except Exception as exc:
            raise ValueError(f"Unable to read image pixel data: {exc}") from exc
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must have at least three colour channels")
    return array[:, :, :3]


def tissue_fraction(image, *, background_threshold: int = 235) -> float:
    """Return the fraction of non-background pixels in an RGB image.

    A pixel is background when every channel is at or above
    ``background_threshold`` (near-white). This is a coarse tissue-presence
    screen only; no stain normalization is applied.
    """
    array = _rgb_array(image)
    if array.size == 0:
        return 0.0
    tissue = (array < background_threshold).any(axis=2)
    return float(tissue.mean())


def _otsu_threshold(values: np.ndarray) -> int:
    """Return the Otsu threshold for uint8 values (0 when values are constant)."""
    histogram = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = histogram.sum()
    if total == 0:
        return 0
    levels = np.arange(256, dtype=np.float64)
    weight_low = np.cumsum(histogram)
    weight_high = total - weight_low
    cumulative_mean = np.cumsum(histogram * levels)
    mean_low = np.divide(cumulative_mean, weight_low, out=np.zeros(256), where=weight_low > 0)
    mean_high = np.divide(
        cumulative_mean[-1] - cumulative_mean, weight_high, out=np.zeros(256), where=weight_high > 0
    )
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    return int(np.argmax(between))


def tissue_mask(
    image,
    *,
    background_threshold: int = 235,
    min_saturation: int = 15,
) -> np.ndarray:
    """Return a boolean ``(H, W)`` tissue mask for a low-resolution slide image.

    Tissue = HSV saturation above an Otsu threshold (floored at
    ``min_saturation`` so near-grey slides are not split arbitrarily) AND not
    near-white. Stained tissue is saturated; glass and pen-free background are
    not. This is a sampling aid, not a segmentation claim.
    """
    array = _rgb_array(image).astype(np.int16)
    maximum = array.max(axis=2)
    minimum = array.min(axis=2)
    saturation = np.where(
        maximum > 0, (maximum - minimum) * 255 // np.maximum(maximum, 1), 0
    ).astype(np.uint8)
    threshold = max(_otsu_threshold(saturation), min_saturation)
    not_white = (array < background_threshold).any(axis=2)
    return (saturation > threshold) & not_white
