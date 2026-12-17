"""Resolution-aware patch reading (which pyramid level, how many pixels, where on the slide).

Patches are defined by physical size: ``patch_size`` output pixels at
``target_mpp`` microns per pixel. Each patch is read from the coarsest pyramid
level that is still at least as fine as the target (never upsampled) and then
resized to ``patch_size``. All patch coordinates are level-0 pixels, which is
the coordinate convention of OpenSlide's ``read_region``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pik3ca_wsi_mil.extraction.errors import DataValidationError, MissingResolutionError
from pik3ca_wsi_mil.extraction.resolution import PhysicalResolution

# A level counts as "at least as fine as the target" within this relative
# tolerance, so e.g. a 0.502 um/px level is used directly for a 0.5 target.
_LEVEL_MPP_TOLERANCE = 0.01
MASK_MAX_SIDE = 2048


@dataclass(frozen=True)
class PatchReadPlan:
    """How one patch of the requested physical size is read from a slide."""

    patch_size: int
    target_mpp: float
    slide_mpp: float
    level: int
    level_mpp: float
    read_size: int  # pixels read at ``level`` (square)
    footprint: int  # level-0 pixels covered by one patch (square)

    @property
    def field_of_view_um(self) -> float:
        """Physical edge length covered by one patch, in microns."""
        return self.footprint * self.slide_mpp


@dataclass(frozen=True)
class PatchSample:
    """One accepted tissue patch; ``x``/``y`` are level-0 pixel coordinates."""

    x: int
    y: int
    level: int
    read_size: int
    footprint: int
    tissue_fraction: float
    image: Any = field(default=None, compare=False, repr=False)


def _slide_mpp(resolution: PhysicalResolution) -> float | None:
    """Return the mean of the known MPP axes, or None when none is usable."""
    values = [v for v in (resolution.mpp_x, resolution.mpp_y) if v is not None]
    if not values:
        return None
    value = sum(values) / len(values)
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def select_level(
    resolution: PhysicalResolution,
    level_downsamples: list[float],
    *,
    target_mpp: float,
) -> int:
    """Return the coarsest level whose MPP is not coarser than ``target_mpp``.

    Raises :class:`DataValidationError` when slide MPP is unknown or the slide
    is coarser than the target at level 0 (that would require upsampling).
    """
    slide_mpp = _slide_mpp(resolution)
    if slide_mpp is None:
        raise MissingResolutionError(
            "Slaytta fiziksel çözünürlük (MPP) bilgisi yok; patch boyutu belirlenemiyor."
        )
    if not level_downsamples:
        raise DataValidationError("Slayt pyramid level bilgisi yok.")
    limit = target_mpp * (1.0 + _LEVEL_MPP_TOLERANCE)
    if slide_mpp * level_downsamples[0] > limit:
        raise DataValidationError(
            f"Slayt çözünürlüğü ({slide_mpp:.3f} µm/px) hedeften ({target_mpp} µm/px) "
            "daha kaba; büyütme yapılmaz."
        )
    best = 0
    for index, downsample in enumerate(level_downsamples):
        if math.isfinite(downsample) and downsample > 0 and slide_mpp * downsample <= limit:
            if downsample > level_downsamples[best]:
                best = index
    return best


def plan_patch_read(metadata, *, patch_size: int, target_mpp: float) -> PatchReadPlan:
    """Compute level, read size and level-0 footprint for one patch."""
    if isinstance(patch_size, bool) or not isinstance(patch_size, int) or patch_size < 1:
        raise DataValidationError("patch_size pozitif bir tamsayı olmalıdır.")
    if not math.isfinite(target_mpp) or target_mpp <= 0:
        raise DataValidationError("target_mpp sonlu ve pozitif bir sayı olmalıdır.")
    downsamples = list(metadata.level_downsamples)
    level = select_level(metadata.resolution, downsamples, target_mpp=target_mpp)
    slide_mpp = _slide_mpp(metadata.resolution)
    level_mpp = slide_mpp * downsamples[level]
    read_size = max(1, round(patch_size * target_mpp / level_mpp))
    footprint = max(1, round(read_size * downsamples[level]))
    return PatchReadPlan(
        patch_size=patch_size,
        target_mpp=float(target_mpp),
        slide_mpp=slide_mpp,
        level=level,
        level_mpp=level_mpp,
        read_size=read_size,
        footprint=footprint,
    )


def read_patch(reader, sample: PatchSample, patch_size: int):
    """Read one sampled patch and return an RGB image of ``patch_size`` pixels."""
    from PIL import Image

    image = reader.read_region(
        (sample.x, sample.y), sample.level, (sample.read_size, sample.read_size)
    )
    if getattr(image, "mode", "RGB") != "RGB":
        image = image.convert("RGB")
    if image.size != (patch_size, patch_size):
        image = image.resize((patch_size, patch_size), Image.Resampling.LANCZOS)
    return image


def _cell_coverage(mask: np.ndarray, x0: np.ndarray, y0: np.ndarray, size: float) -> np.ndarray:
    """Mean mask value inside each square cell, using an integral image."""
    height, width = mask.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    left = np.clip(np.floor(x0).astype(int), 0, width - 1)
    top = np.clip(np.floor(y0).astype(int), 0, height - 1)
    right = np.clip(np.maximum(np.ceil(x0 + size).astype(int), left + 1), 1, width)
    bottom = np.clip(np.maximum(np.ceil(y0 + size).astype(int), top + 1), 1, height)
    area = (right - left) * (bottom - top)
    total = integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]
    return total / np.maximum(area, 1)
