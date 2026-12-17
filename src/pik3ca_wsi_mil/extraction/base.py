"""Common feature extractor interface."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExtractorConfig:
    """Configuration for a feature extractor."""
    name: str
    input_dim: int
    patch_size: int
    target_mpp: float | None = None
    normalization: str = "imagenet"
    model_source: str = "torchvision"
    model_kwargs: dict[str, Any] | None = None
    # Bump whenever patch reading, resizing or tensor preprocessing changes so
    # features produced by an older pipeline are never silently reused.
    preprocessing_version: str = ""


def extractor_config_hash(config: ExtractorConfig) -> str:
    """Stable short hash of every setting that affects extracted features."""
    payload = json.dumps(
        {
            "name": config.name,
            "input_dim": config.input_dim,
            "patch_size": config.patch_size,
            "target_mpp": config.target_mpp,
            "normalization": config.normalization,
            "model_source": config.model_source,
            "model_kwargs": config.model_kwargs or {},
            "preprocessing_version": config.preprocessing_version,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ExtractionResult:
    """Result of feature extraction for one slide."""
    slide_id: str
    features: Any  # numpy array or tensor
    patch_coords: list[tuple[int, int]] | None = None
    patch_level: int | None = None
    extractor_name: str = ""
    extractor_version: str = ""
    config_hash: str = ""


class FeatureExtractor(ABC):
    """Abstract base class for feature extractors."""

    @property
    @abstractmethod
    def config(self) -> ExtractorConfig:
        """Return the extractor configuration."""
        pass

    @abstractmethod
    def load(self, device: str = "cpu") -> None:
        """Load the model onto the specified device."""
        pass

    @abstractmethod
    def extract(self, image: Any) -> Any:
        """Extract features from a preprocessed image batch.
        
        Args:
            image: Preprocessed image tensor/batch
            
        Returns:
            Feature tensor/array of shape (batch_size, feature_dim)
        """
        pass

    @abstractmethod
    def preprocess(self, image: Any) -> Any:
        """Preprocess a PIL image or numpy array for the model.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Preprocessed tensor ready for the model
        """
        pass

    @abstractmethod
    def unload(self) -> None:
        """Unload the model and free resources."""
        pass

    def get_provenance(self) -> dict[str, Any]:
        """Return provenance information for reproducibility."""
        return {
            "extractor_name": self.config.name,
            "input_dim": self.config.input_dim,
            "patch_size": self.config.patch_size,
            "target_mpp": self.config.target_mpp,
            "normalization": self.config.normalization,
            "model_source": self.config.model_source,
            "model_kwargs": self.config.model_kwargs or {},
            "preprocessing_version": self.config.preprocessing_version,
            "config_hash": extractor_config_hash(self.config),
        }
