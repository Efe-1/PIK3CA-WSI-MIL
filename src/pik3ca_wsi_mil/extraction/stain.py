"""Reinhard stain normalisation per slide, on the GPU (Reinhard et al. 2001, IEEE CG&A).

Why: the hospitals' slides differ in stain and scanner colour (hospital A8 is clearly purple); the model then
learns colour instead of morphology, and the hospital is 98% predictable from the features.

How (per slide, label-free, the same rule for every slide):
  1. colour statistics of the slide: mean and standard deviation of L*, a*, b* (CIELAB) over the TISSUE pixels
     of up to 256 random patches of the slide (pixels with L* > 88 are background and are ignored);
  2. every tissue pixel of every patch: lab' = (lab - mean_slide) / std_slide * std_ref + mean_ref;
     background pixels are left unchanged;
  3. back to RGB, then the extractor's own normalisation.
The reference (mean_ref, std_ref) is the median of the per-slide statistics of the whole cohort
(data/tcga_brca/stain_reference.json, computed once by scripts/stain_reference.py; no labels are used).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

BACKGROUND_L = 88.0
_M = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_WHITE = torch.tensor([0.950456, 1.0, 1.088754])


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """rgb [N, 3, H, W] in 0..1 (sRGB) -> lab [N, 3, H, W] (L 0..100)."""
    lin = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = torch.einsum("ij,njhw->nihw", _M.to(rgb), lin) / _WHITE.to(rgb).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    fy = (lab[:, 0] + 16) / 116
    f = torch.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    xyz = torch.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * _WHITE.to(lab).view(1, 3, 1, 1)
    lin = torch.einsum("ij,njhw->nihw", torch.linalg.inv(_M).to(lab), xyz).clamp(0, 1)
    return torch.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin).clamp(0, 1)


def slide_stats(rgb: torch.Tensor) -> torch.Tensor:
    """[6] = mean L,a,b and std L,a,b over the tissue pixels of a batch of patches (rgb 0..1)."""
    lab = rgb_to_lab(rgb)
    mask = lab[:, 0] <= BACKGROUND_L
    px = lab.permute(1, 0, 2, 3)[:, mask]          # [3, tissue pixels]
    if px.shape[1] < 100:                          # almost no tissue: no change
        px = lab.permute(1, 0, 2, 3).reshape(3, -1)
    return torch.cat([px.mean(1), px.std(1).clamp_min(1e-3)])


def normalise(rgb: torch.Tensor, stats: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    lab = rgb_to_lab(rgb)
    mask = (lab[:, :1] <= BACKGROUND_L)
    mu_s, sd_s, mu_r, sd_r = (v.view(1, 3, 1, 1) for v in (stats[:3], stats[3:], ref[:3], ref[3:]))
    out = lab_to_rgb((lab - mu_s) / sd_s * sd_r + mu_r)
    return torch.where(mask, out, rgb)


def load_reference(path: Path) -> torch.Tensor:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return torch.tensor(d["mean_lab"] + d["std_lab"], dtype=torch.float32)


class StainNormalised:
    """Wraps an extractor whose preprocessing is ToTensor + Normalize (``gpu_mean_std``): same model, features
    saved as ``<name>_rh``. library.add_features computes the slide statistics and normalises on the GPU."""

    def __init__(self, base: Any, reference: torch.Tensor, reference_file: str) -> None:
        if not hasattr(base, "gpu_mean_std"):
            raise ValueError(f"{base.config.name}: stain normalisation needs a ToTensor+Normalize extractor")
        self.base = base
        self.gpu_mean_std = base.gpu_mean_std
        self.stain_reference = reference
        self.reference_file = reference_file
        self._config = dataclasses.replace(base.config, name=base.config.name + "_rh",
                                           preprocessing_version=base.config.preprocessing_version + "+reinhard-v1")

    @property
    def config(self):
        return self._config

    @property
    def _device(self):
        return self.base._device

    def extract(self, image):
        return self.base.extract(image)

    def get_provenance(self) -> dict:
        return {**self.base.get_provenance(), "stain_normalisation": "Reinhard per slide (CIELAB, tissue pixels)",
                "stain_reference": self.reference_file,
                "stain_reference_values": [round(float(v), 4) for v in self.stain_reference]}
