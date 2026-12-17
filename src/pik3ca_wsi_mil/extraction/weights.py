"""Feature-extractor weights: where they are and how they are verified.

The weights were downloaded once by WSI-Research-Platform (official Hugging Face repositories, pinned commits)
into ``%APPDATA%/WSI Research/model_cache/extractors/<extractor>/<commit[:12]>/`` next to a ``weights.json``
manifest (files with SHA-256). Extraction loads only these local files, after re-checking every SHA-256;
nothing is downloaded here.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pik3ca_wsi_mil.extraction.errors import DataValidationError

MANIFEST = "weights.json"
LICENCE_CHECKED = "2026-10-18"


@dataclass(frozen=True)
class WeightsSpec:
    extractor: str
    repo: str
    revision: str  # exact commit of the official repository
    files: tuple[str, ...]
    licence: str
    licence_url: str
    gated: bool
    approx_size: str
    citation: str


SPECS: dict[str, WeightsSpec] = {
    "phikon": WeightsSpec(
        extractor="phikon",
        repo="owkin/phikon",
        revision="057cc0295895c2df3dd7681a89680da6015cbefe",
        files=("config.json", "preprocessor_config.json", "model.safetensors"),
        licence="Owkin Non-Commercial License (non-profit, non-commercial research only; no use in connection "
                "with patent applications; Results and derivative works non-commercial only)",
        licence_url="https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt",
        gated=False,
        approx_size="about 350 MB",
        citation="Filiot A. et al. Scaling Self-Supervised Learning for Histopathology with Masked Image "
                 "Modeling. medRxiv 2023. doi:10.1101/2023.07.21.23292757",
    ),
    "hoptimus": WeightsSpec(
        extractor="hoptimus",
        repo="bioptimus/H-optimus-0",
        revision="b145cc1e6c6b30d3251aa8b1f844e6974188a743",
        files=("config.json", "pytorch_model.bin"),
        licence="Apache-2.0 (gated on Hugging Face: each user shares contact details to download; provided "
                "as-is, not approved by any regulatory body)",
        licence_url="https://huggingface.co/bioptimus/H-optimus-0",
        gated=True,
        approx_size="about 4.5 GB",
        citation="Saillard C. et al. H-optimus-0. Bioptimus, 2024. https://github.com/bioptimus/releases",
    ),
    "resnet50": WeightsSpec(
        extractor="resnet50",
        repo="torchvision/resnet50 (IMAGENET1K_V1)",
        revision="0676ba61",  # hash prefix in torchvision's file name resnet50-0676ba61.pth
        files=("resnet50-0676ba61.pth",),
        licence="BSD-3-Clause (torchvision)",
        licence_url="https://github.com/pytorch/vision/blob/main/LICENSE",
        gated=False,
        approx_size="about 100 MB",
        citation="He K. et al. Deep Residual Learning for Image Recognition. CVPR 2016",
    ),
}

PROJECT_WEIGHTS = Path(__file__).resolve().parents[3] / "_model_weights"   # <project>/_model_weights/<extractor>/<rev>/


def model_cache_dir() -> Path:
    # Same cache as WSI-Research-Platform (weights were downloaded and verified there).
    return Path(os.environ.get("APPDATA", Path.home())) / "WSI Research" / "model_cache"


def weights_dir(extractor: str, root: Path | None = None) -> Path:
    """The app cache folder; if it has no manifest, the project's own copy in _model_weights/."""
    spec = SPECS[extractor]
    if root is not None:
        return root / "extractors" / extractor / spec.revision[:12]
    cache = model_cache_dir() / "extractors" / extractor / spec.revision[:12]
    local = PROJECT_WEIGHTS / extractor / spec.revision[:12]
    return cache if (cache / MANIFEST).exists() or not (local / MANIFEST).exists() else local


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(extractor: str, root: Path | None = None) -> dict[str, Any] | None:
    path = weights_dir(extractor, root) / MANIFEST
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def verified_files(extractor: str, root: Path | None = None) -> Path:
    """The local weights folder after re-checking every file's SHA-256 against the manifest."""
    spec = SPECS[extractor]
    folder = weights_dir(extractor, root)
    manifest = read_manifest(extractor, root)
    if manifest is None:
        raise DataValidationError(
            f"{spec.repo} weights are not installed (expected in {folder}). Install them under Settings › "
            "WSI-Research-Platform's Feature-extractor weights.")
    if manifest.get("revision") != spec.revision:
        raise DataValidationError(f"Installed {spec.repo} weights are revision {manifest.get('revision')}; "
                                  f"this application requires {spec.revision}.")
    for name in spec.files:
        path = folder / name
        expected = (manifest.get("files") or {}).get(name, {}).get("sha256")
        if not path.is_file() or expected is None:
            raise DataValidationError(f"{spec.repo}: file {name} is missing; reinstall the weights.")
        if _sha256(path) != expected:
            raise DataValidationError(f"{spec.repo}: file {name} does not match its recorded SHA-256 "
                                      "(damaged or replaced); reinstall the weights.")
    return folder
