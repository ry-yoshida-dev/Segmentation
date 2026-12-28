"""The weights every backend offers, in one catalog."""

from model_downloader import ModelCatalog

from .mask_classification.weights import MASK_CLASSIFICATION_WEIGHTS
from .pixel_classification.weights import PIXEL_CLASSIFICATION_WEIGHTS

SEGMENTATION_WEIGHTS: ModelCatalog = ModelCatalog(weights=(*MASK_CLASSIFICATION_WEIGHTS, *PIXEL_CLASSIFICATION_WEIGHTS))
"""
All weights the presets of this package name, with their pinned files, digests, licensing and origin.

Each backend declares its own weights in its folder. They are named after where they are published, such as
``"coco_panoptic_eomt_small_640_2x"``, and are also found by the id of their Hugging Face repository,
``"tue-mps/coco_panoptic_eomt_small_640_2x"``.
"""
