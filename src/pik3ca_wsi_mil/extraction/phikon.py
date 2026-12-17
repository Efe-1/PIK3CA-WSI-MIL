"""Phikon (owkin/phikon, the original ViT-B/16, not Phikon-v2) feature extractor.

Follows the official usage: ``ViTModel.from_pretrained(..., add_pooling_layer=False)``, the repository's
``AutoImageProcessor`` (resize to 224, ImageNet mean/std from ``preprocessor_config.json``), features =
the CLS token of the last hidden state (768 values). Tiles are 224 px at 0.5 µm/px (20x, as in the Phikon
paper). Weights are loaded only from the verified local copy (``weights.verified_files``) - never
downloaded here - and the safetensors format is used (no pickle).

Licence: Owkin Non-Commercial License - see ``weights.SPECS["phikon"]``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pik3ca_wsi_mil.extraction.errors import DataValidationError, DependencyError
from pik3ca_wsi_mil.extraction.base import ExtractorConfig, FeatureExtractor

PHIKON_REVISION = "057cc0295895c2df3dd7681a89680da6015cbefe"


class PhikonExtractor(FeatureExtractor):
    _CONFIG = ExtractorConfig(
        name="phikon",
        input_dim=768,
        patch_size=224,
        target_mpp=0.5,
        normalization="imagenet (repository preprocessor_config.json)",
        model_source="huggingface",
        model_kwargs={"repo": "owkin/phikon", "revision": PHIKON_REVISION, "output": "last_hidden_state[:, 0] (CLS)",
                      "weights_file": "model.safetensors"},
        preprocessing_version="phikon-vitprocessor-v1",
    )

    # the repository processor = resize to 224 (no-op for 224 px library patches) + ToTensor + Normalize(ImageNet):
    # library.add_features may do it on the GPU (checked against the processor: same features)
    gpu_mean_std = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def __init__(self) -> None:
        self._model: Any = None
        self._processor: Any = None
        self._device = "cpu"
        self._provenance: dict[str, Any] = {}

    @property
    def config(self) -> ExtractorConfig:
        return self._CONFIG

    def load(self, device: str = "cpu") -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, ViTModel
        except ImportError as exc:
            raise DependencyError("Phikon needs PyTorch and the transformers package.") from exc
        from pik3ca_wsi_mil.extraction import weights

        folder = weights.verified_files("phikon")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self._device = device
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # the checkpoint's unused pooler weights are expected (CLS token is used)
        self._processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
        self._model, info = ViTModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                                     add_pooling_layer=False, output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise DataValidationError(f"Phikon weights do not match the model ({len(info['missing_keys'])} missing, "
                                      f"{len(info['mismatched_keys'])} mismatched).")
        self._model.to(device).eval()
        manifest = weights.read_manifest("phikon") or {}
        self._provenance = {"weights_repo": "owkin/phikon", "weights_revision": PHIKON_REVISION,
                            "weights_sha256": manifest.get("files", {}).get("model.safetensors", {}).get("sha256"),
                            "extractor_version": f"owkin/phikon@{PHIKON_REVISION[:12]}"}

    def preprocess(self, image: Any) -> Any:
        if self._processor is None:
            raise RuntimeError("Extractor not loaded. Call load() first.")
        from PIL import Image

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self._processor(images=image, return_tensors="pt")["pixel_values"][0]

    def extract(self, image: Any) -> Any:
        if self._model is None:
            raise RuntimeError("Extractor not loaded. Call load() first.")
        import torch

        if image.ndim == 3:
            image = image.unsqueeze(0)
        try:
            with torch.inference_mode():
                outputs = self._model(pixel_values=image.to(self._device))
                return outputs.last_hidden_state[:, 0].float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            raise DataValidationError("Not enough GPU memory for Phikon; choose CPU or close other GPU programs.") from exc

    def unload(self) -> None:
        import torch

        self._model = None
        self._processor = None
        if self._device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_provenance(self) -> dict[str, Any]:
        return {**super().get_provenance(), **self._provenance}


def create_phikon_extractor() -> PhikonExtractor:
    return PhikonExtractor()
