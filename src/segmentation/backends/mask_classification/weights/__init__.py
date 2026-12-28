"""The pinned checkpoints of every family of the ``mask_classification`` backend."""

from model_downloader import ModelWeights

from .eomt import EOMT_WEIGHTS
from .eomt_dinov3 import EOMT_DINOV3_WEIGHTS
from .mask2former import MASK2FORMER_WEIGHTS
from .rf_detr import RF_DETR_WEIGHTS

MASK_CLASSIFICATION_WEIGHTS: tuple[ModelWeights, ...] = (
    *EOMT_WEIGHTS,
    *EOMT_DINOV3_WEIGHTS,
    *MASK2FORMER_WEIGHTS,
    *RF_DETR_WEIGHTS,
)
"""Every checkpoint the ``mask_classification`` presets name; ``SEGMENTATION_WEIGHTS`` takes them in."""

__all__ = ["MASK_CLASSIFICATION_WEIGHTS"]
