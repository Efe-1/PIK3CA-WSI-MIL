"""ResNet50 (ImageNet) baseline feature extractor, in the form used by most MIL papers (CLAM, Lu et al. 2021).

torchvision ResNet50 with the original ImageNet weights (IMAGENET1K_V1, file resnet50-0676ba61.pth), cut after
``layer3`` and average-pooled: 1024 values per patch. (The last block, ``layer4``, is the most ImageNet-specific;
CLAM and the later benchmarks that compare pathology foundation models with ImageNet use this truncated form.)
Input: 224 px patches at 0.5 µm/px, ImageNet mean/std. Not trained on pathology: it is the "no pathology
pretraining" reference for Phikon and H-optimus-0.

Weights are read only from a local file whose SHA-256 is checked (``weights.verified_files("resnet50")``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pik3ca_wsi_mil.extraction.base import ExtractorConfig, FeatureExtractor
from pik3ca_wsi_mil.extraction.errors import DataValidationError, DependencyError

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ResNet50TruncExtractor(FeatureExtractor):
    _CONFIG = ExtractorConfig(
        name="resnet50",
        input_dim=1024,
        patch_size=224,
        target_mpp=0.5,
        normalization=f"imagenet mean {MEAN} std {STD}",
        model_source="torchvision",
        model_kwargs={"architecture": "resnet50", "weights": "IMAGENET1K_V1", "cut": "after layer3",
                      "pool": "adaptive average", "weights_file": "resnet50-0676ba61.pth"},
        preprocessing_version="resnet50trunc-imagenet-v1",
    )

    # preprocessing is exactly ToTensor + Normalize(MEAN, STD): library.add_features may do it on the GPU
    gpu_mean_std = (MEAN, STD)

    def __init__(self) -> None:
        self._model: Any = None
        self._transform: Any = None
        self._device = "cpu"
        self._provenance: dict[str, Any] = {}

    @property
    def config(self) -> ExtractorConfig:
        return self._CONFIG

    def load(self, device: str = "cpu") -> None:
        try:
            import torch
            from torch import nn
            from torchvision import models, transforms
        except ImportError as exc:
            raise DependencyError("ResNet50 needs PyTorch and torchvision.") from exc
        from pik3ca_wsi_mil.extraction import weights

        folder = weights.verified_files("resnet50")
        net = models.resnet50(weights=None)
        state = torch.load(folder / "resnet50-0676ba61.pth", map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        model = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3,
                              nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self._device = device
        self._model = model.to(device).eval()
        self._transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])
        manifest = weights.read_manifest("resnet50") or {}
        self._provenance = {"weights": "torchvision IMAGENET1K_V1",
                            "weights_sha256": manifest.get("files", {}).get("resnet50-0676ba61.pth", {}).get("sha256"),
                            "extractor_version": "torchvision-resnet50-IMAGENET1K_V1-trunc-layer3"}

    def preprocess(self, image: Any) -> Any:
        if self._transform is None:
            raise RuntimeError("Extractor not loaded. Call load() first.")
        from PIL import Image

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size != (224, 224):
            raise ValueError(f"ResNet50 extractor expects 224 px patches, got {image.size}.")
        return self._transform(image)

    def extract(self, image: Any) -> Any:
        if self._model is None:
            raise RuntimeError("Extractor not loaded. Call load() first.")
        import torch

        if image.ndim == 3:
            image = image.unsqueeze(0)
        try:
            with torch.inference_mode():
                return self._model(image.to(self._device)).float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            raise DataValidationError("Not enough GPU memory for ResNet50.") from exc

    def unload(self) -> None:
        import torch

        self._model = None
        self._transform = None
        if self._device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_provenance(self) -> dict[str, Any]:
        return {**super().get_provenance(), **self._provenance}
