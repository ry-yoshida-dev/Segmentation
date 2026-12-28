"""The pinned checkpoints of every family of the ``pixel_classification`` backend."""

from model_downloader import ModelWeights

from .segformer import SEGFORMER_WEIGHTS
from .upernet import UPERNET_WEIGHTS

PIXEL_CLASSIFICATION_WEIGHTS: tuple[ModelWeights, ...] = (*SEGFORMER_WEIGHTS, *UPERNET_WEIGHTS)
"""Every checkpoint the ``pixel_classification`` presets name; ``SEGMENTATION_WEIGHTS`` takes them in."""

__all__ = ["PIXEL_CLASSIFICATION_WEIGHTS"]
