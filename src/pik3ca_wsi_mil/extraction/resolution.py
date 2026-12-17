"""Parse physical pixel-size metadata without inventing scanner defaults."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


MPP_X_PROPERTY = "openslide.mpp-x"
MPP_Y_PROPERTY = "openslide.mpp-y"


@dataclass(frozen=True)
class PhysicalResolution:
    """Physical microns-per-pixel values, with missing axes left unknown."""

    mpp_x: float | None
    mpp_y: float | None

    @property
    def is_complete(self) -> bool:
        return self.mpp_x is not None and self.mpp_y is not None


def _positive_finite_number(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return parsed


def parse_microns_per_pixel(properties: Mapping[str, object]) -> PhysicalResolution:
    """Read OpenSlide's MPP X/Y properties; absent or invalid values stay unknown."""
    return PhysicalResolution(
        mpp_x=_positive_finite_number(properties.get(MPP_X_PROPERTY)),
        mpp_y=_positive_finite_number(properties.get(MPP_Y_PROPERTY)),
    )
