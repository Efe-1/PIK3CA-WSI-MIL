"""Which grid cells of a slide are tissue: every candidate patch (not a random subset).

Same selection as the earlier random sampler (the method of all earlier feature sets):
  1. tissue mask on a low-resolution thumbnail (Otsu on HSV saturation);
  2. non-overlapping level-0 grid of 112 um x 112 um cells (224 px at 0.5 um/px);
  3. candidate cells: mask coverage >= min_tissue_fraction;
  4. each candidate is read and resized to 224 px, and kept if its own tissue fraction also passes.
Step 4 is done by the caller (``library.build_slide``), which streams the patches in batches.
"""

from __future__ import annotations

import math

import numpy as np

from .image_quality import tissue_mask
from .patch_sampler import MASK_MAX_SIDE, _cell_coverage, plan_patch_read


def tissue_candidates(reader, *, patch_size: int, target_mpp: float, min_tissue_fraction: float = 0.5,
                      background_threshold: int = 235):
    """(plan, candidate level-0 coordinates [M, 2] in row-major order, grid cell count)."""
    metadata = reader.metadata
    plan = plan_patch_read(metadata, patch_size=patch_size, target_mpp=target_mpp)
    width0, height0 = metadata.dimensions
    extent = math.ceil(plan.read_size * metadata.level_downsamples[plan.level])
    columns = (width0 - extent) // plan.footprint + 1
    rows = (height0 - extent) // plan.footprint + 1
    thumbnail, _ = reader.read_thumbnail(MASK_MAX_SIDE)
    mask = tissue_mask(thumbnail, background_threshold=background_threshold)
    sx, sy = mask.shape[1] / width0, mask.shape[0] / height0
    gx, gy = np.meshgrid(np.arange(columns), np.arange(rows))
    cx = (gx.ravel() * plan.footprint).astype(np.int64)
    cy = (gy.ravel() * plan.footprint).astype(np.int64)
    coverage = _cell_coverage(mask, cx * sx, cy * sy, plan.footprint * min(sx, sy))
    keep = np.flatnonzero(coverage >= min_tissue_fraction)
    return plan, np.stack([cx[keep], cy[keep]], axis=1), int(columns * rows)
