"""Lazy, context-managed access to OpenSlide files and basic slide metadata."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from pik3ca_wsi_mil.extraction.errors import DataValidationError, DependencyError
from pik3ca_wsi_mil.extraction.resolution import PhysicalResolution, parse_microns_per_pixel


@dataclass(frozen=True)
class SlideMetadata:
    """Filesystem/reader metadata; this is not a patient identity or quality claim."""

    path: str
    dimensions: tuple[int, int]
    level_count: int
    level_dimensions: tuple[tuple[int, int], ...]
    level_downsamples: tuple[float, ...]
    resolution: PhysicalResolution
    vendor: str | None
    objective_power: str | None


def _integer_pair(value: Any, field_name: str) -> tuple[int, int]:
    try:
        first, second = value
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Slayt metadata alanı geçersiz: {field_name}") from exc
    if (
        isinstance(first, bool)
        or isinstance(second, bool)
        or not isinstance(first, int)
        or not isinstance(second, int)
        or first <= 0
        or second <= 0
    ):
        raise DataValidationError(f"Slayt metadata alanı pozitif tam sayılardan oluşmalı: {field_name}")
    return first, second


class OpenSlideReader:
    """Open one slide lazily, close native handles reliably, and read explicit regions.

    ``openslide_module`` exists for dependency-free tests. Production callers
    should omit it and let the reader import the installed OpenSlide binding.
    ``read_region`` follows OpenSlide's coordinate convention: location is in
    level-0 pixels while output size is in pixels at the requested pyramid level.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        openslide_module: ModuleType | Any | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self._openslide_module = openslide_module
        self._slide: Any | None = None

    @property
    def is_open(self) -> bool:
        return self._slide is not None

    def __enter__(self) -> OpenSlideReader:
        if self._slide is not None:
            raise RuntimeError("Slayt okuyucusu zaten açık.")
        if not self.path.exists() or not self.path.is_file():
            raise DataValidationError(f"WSI dosyası bulunamadı veya dosya değil: {self.path}")
        try:
            module = self._openslide_module or importlib.import_module("openslide")
        except (ImportError, OSError) as exc:
            raise DependencyError(
                "OpenSlide Python paketi veya Windows yerel kütüphaneleri kullanılamıyor."
            ) from exc
        try:
            self._slide = module.OpenSlide(str(self.path))
        except Exception as exc:
            self._slide = None
            raise DataValidationError(f"Slayt OpenSlide ile açılamadı: {self.path}: {exc}") from exc
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Close the native slide handle; safe to call more than once."""
        slide, self._slide = self._slide, None
        if slide is not None:
            slide.close()

    def _require_open(self):
        if self._slide is None:
            raise RuntimeError("Slayt okuyucusu açık değil; with bloğu içinde kullanın.")
        return self._slide

    @property
    def metadata(self) -> SlideMetadata:
        slide = self._require_open()
        try:
            dimensions = _integer_pair(slide.dimensions, "dimensions")
            level_count = slide.level_count
            if isinstance(level_count, bool) or not isinstance(level_count, int) or level_count < 1:
                raise DataValidationError("Slayt pyramid level_count değeri geçersiz.")
            level_dimensions = tuple(
                _integer_pair(value, "level_dimensions")
                for value in slide.level_dimensions
            )
            downsamples = tuple(float(value) for value in slide.level_downsamples)
            if len(level_dimensions) != level_count or len(downsamples) != level_count:
                raise DataValidationError("Slayt level metadata uzunlukları uyuşmuyor.")
            if any(not math.isfinite(value) or value <= 0 for value in downsamples):
                raise DataValidationError("Slayt level downsample metadata değeri geçersiz.")
            properties = slide.properties
            if not isinstance(properties, Mapping):
                raise DataValidationError("Slayt properties metadata alanı eşlenebilir olmalı.")
        except DataValidationError:
            raise
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise DataValidationError(f"Slayt metadata okunamadı: {exc}") from exc

        resolution = parse_microns_per_pixel(properties)
        vendor_value = properties.get("openslide.vendor")
        objective_value = properties.get("openslide.objective-power")
        return SlideMetadata(
            path=str(self.path),
            dimensions=dimensions,
            level_count=level_count,
            level_dimensions=level_dimensions,
            level_downsamples=downsamples,
            resolution=resolution,
            vendor=vendor_value if isinstance(vendor_value, str) and vendor_value else None,
            objective_power=(
                objective_value
                if isinstance(objective_value, str) and objective_value
                else None
            ),
        )

    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
    ):
        """Read one explicit region and return it as an RGB image.

        OpenSlide returns premultiplied RGBA where unscanned areas are fully
        transparent. Those pixels are composited onto white so they read as
        background rather than as black "tissue".
        """
        slide = self._require_open()
        if isinstance(level, bool) or not isinstance(level, int):
            raise DataValidationError("Slayt pyramid level tam sayı olmalıdır.")
        try:
            x, y = location
            width, height = size
        except (TypeError, ValueError) as exc:
            raise DataValidationError("Bölge konumu ve boyutu ikişer tam sayı olmalıdır.") from exc
        values = (x, y, width, height)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise DataValidationError("Bölge koordinatları ve boyutu tam sayı olmalıdır.")
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise DataValidationError("Bölge koordinatları negatif olamaz; boyut pozitif olmalıdır.")

        metadata = self.metadata
        if not 0 <= level < metadata.level_count:
            raise DataValidationError(f"Slayt pyramid level aralık dışında: {level}")
        if x >= metadata.dimensions[0] or y >= metadata.dimensions[1]:
            raise DataValidationError("Bölge başlangıcı slayt boyutlarının dışında.")
        level_width, level_height = metadata.level_dimensions[level]
        if width > level_width or height > level_height:
            raise DataValidationError("İstenen bölge boyutu seçilen pyramid seviyesinden büyük.")
        # The last output pixel's level-0 origin must lie inside the slide.
        # Real pyramids have non-integer downsamples, and OpenSlide reports the
        # MEAN of the x and y ratios (e.g. 32.028 for a level whose x ratio is
        # 32.010), so ``(width - 1) * mean_downsample`` can overshoot on one axis
        # even for a full-level read. Each axis is checked with its own ratio.
        downsample_x = metadata.dimensions[0] / level_width
        downsample_y = metadata.dimensions[1] / level_height
        if (
            x + math.floor((width - 1) * downsample_x) >= metadata.dimensions[0]
            or y + math.floor((height - 1) * downsample_y) >= metadata.dimensions[1]
        ):
            raise DataValidationError("İstenen bölge slayt sınırlarının dışına taşıyor.")
        try:
            image = slide.read_region((x, y), level, (width, height))
        except Exception as exc:
            raise DataValidationError(f"Slayt bölgesi okunamadı: {exc}") from exc
        if getattr(image, "size", None) != (width, height):
            raise DataValidationError("OpenSlide beklenen boyutta bir bölge döndürmedi.")
        return _to_rgb_on_white(image)

    def read_thumbnail(self, max_side: int = 2048) -> tuple[Any, int]:
        """Return ``(rgb_image, level)`` for the finest level fitting ``max_side``.

        Falls back to the coarsest level when no level fits. The image covers
        the whole slide, so level-0 coordinates map to it by dividing by that
        level's downsample.
        """
        if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 1:
            raise DataValidationError("max_side pozitif bir tam sayı olmalıdır.")
        metadata = self.metadata
        level = metadata.level_count - 1
        for index, (width, height) in enumerate(metadata.level_dimensions):
            if max(width, height) <= max_side:
                level = index
                break
        return self.read_region((0, 0), level, metadata.level_dimensions[level]), level


def _to_rgb_on_white(image):
    """Composite an RGBA image onto white; pass RGB images through unchanged."""
    mode = getattr(image, "mode", None)
    if mode == "RGB":
        return image
    if mode != "RGBA":
        return image.convert("RGB")
    from PIL import Image

    background = Image.new("RGB", image.size, (255, 255, 255))
    background.paste(image, mask=image.getchannel("A"))
    return background
