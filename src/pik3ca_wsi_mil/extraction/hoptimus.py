"""H-optimus-0 (bioptimus/H-optimus-0) feature extractor, following the official model card.

Official instructions: ``timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
dynamic_img_size=False)``; images of 224 x 224 px extracted at 0.5 µm/px; ``ToTensor`` then ``Normalize``
with mean (0.707223, 0.578729, 0.703617) and std (0.211883, 0.230117, 0.177517); output 1536 values;
mixed precision (float16) recommended on CUDA.

Here the same model is built from the repository's ``config.json`` (the architecture and ``model_args`` that
timm's hf-hub loader reads), with ``init_values=1e-5`` and ``dynamic_img_size=False``; the downloaded,
SHA-256-verified ``pytorch_model.bin`` is then loaded with ``torch.load(weights_only=True)`` and a strict
key check. Nothing is downloaded here. (The earlier module used transformers and ImageNet normalisation,
which did not follow the model card.)

Licence: Apache-2.0; gated download - see ``weights.SPECS["hoptimus"]``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from pik3ca_wsi_mil.extraction.errors import DataValidationError, DependencyError
from pik3ca_wsi_mil.extraction.base import ExtractorConfig, FeatureExtractor

HOPTIMUS_REVISION = "b145cc1e6c6b30d3251aa8b1f844e6974188a743"
MEAN = (0.707223, 0.578729, 0.703617)
STD = (0.211883, 0.230117, 0.177517)


class HOptimusExtractor(FeatureExtractor):
    _CONFIG = ExtractorConfig(
        name="hoptimus",
        input_dim=1536,
        patch_size=224,
        target_mpp=0.5,
        normalization=f"mean {MEAN} std {STD} (model card)",
        model_source="huggingface-timm",
        model_kwargs={"repo": "bioptimus/H-optimus-0", "revision": HOPTIMUS_REVISION, "init_values": 1e-5,
                      "dynamic_img_size": False, "output": "model(x) (num_classes=0)", "weights_file": "pytorch_model.bin",
                      "autocast": "float16 on CUDA"},
        preprocessing_version="hoptimus0-modelcard-v1",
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
            import timm
            import torch
            from torchvision import transforms
        except ImportError as exc:
            raise DependencyError("H-optimus-0 needs PyTorch, torchvision and the timm package.") from exc
        from pik3ca_wsi_mil.extraction import weights

        folder = weights.verified_files("hoptimus")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        architecture = config.get("architecture")
        if not architecture:
            raise DataValidationError("H-optimus-0 config.json names no timm architecture.")
        args = dict(config.get("model_args") or {})
        args.update(init_values=1e-5, dynamic_img_size=False)
        args.setdefault("num_classes", config.get("num_classes", 0))
        if config.get("global_pool"):
            args.setdefault("global_pool", config["global_pool"])
        # timm's hf-hub loader builds the model at the repository's input size (224 px, fixed), not the
        # architecture's default (518 px for DINOv2 ViT-g); the position embedding depends on it.
        input_size = (config.get("pretrained_cfg") or {}).get("input_size")
        if input_size:
            args.setdefault("img_size", tuple(input_size[-2:]))
        model = timm.create_model(architecture, pretrained=False, **args)
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        try:
            missing, unexpected = model.load_state_dict(state, strict=False)
        except RuntimeError as exc:  # tensor shapes differ from the model built from config.json
            raise DataValidationError(f"H-optimus-0 weights do not match the model built from config.json: {exc}") from exc
        if missing or unexpected:
            raise DataValidationError(f"H-optimus-0 weights do not match the model ({len(missing)} missing, "
                                      f"{len(unexpected)} unexpected keys).")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self._device = device
        self._model = model.to(device).eval()
        self._transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])
        manifest = weights.read_manifest("hoptimus") or {}
        self._provenance = {"weights_repo": "bioptimus/H-optimus-0", "weights_revision": HOPTIMUS_REVISION,
                            "weights_sha256": manifest.get("files", {}).get("pytorch_model.bin", {}).get("sha256"),
                            "timm_architecture": architecture, "timm_version": timm.__version__,
                            "extractor_version": f"bioptimus/H-optimus-0@{HOPTIMUS_REVISION[:12]}"}

    def preprocess(self, image: Any) -> Any:
        if self._transform is None:
            raise RuntimeError("Extractor not loaded. Call load() first.")
        from PIL import Image

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size != (224, 224):
            raise ValueError(f"H-optimus-0 expects 224 px patches, got {image.size}.")
        return self._transform(image)

    def extract(self, image: Any) -> Any:
        if self._model is None:
            raise RuntimeError("Extractor not loaded. Call load() first.")
        import torch

        if image.ndim == 3:
            image = image.unsqueeze(0)
        try:
            with torch.inference_mode():
                if self._device.startswith("cuda"):
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        features = self._model(image.to(self._device))
                else:
                    features = self._model(image.to(self._device))
                return features.float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            raise DataValidationError("Not enough GPU memory for H-optimus-0 (about 3-5 GB are needed in float16); "
                                      "close other GPU programs or use CPU (much slower).") from exc

    def unload(self) -> None:
        import torch

        self._model = None
        self._transform = None
        if self._device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_provenance(self) -> dict[str, Any]:
        return {**super().get_provenance(), **self._provenance}


def create_hoptimus_extractor() -> HOptimusExtractor:
    return HOptimusExtractor()
