"""The packaged presets, each naming weights with the settings they run with."""

from dictconfig_handler import PresetCatalog

from .model import SegmentationModelSettings

SEGMENTATION_PRESETS: PresetCatalog[SegmentationModelSettings] = PresetCatalog(
    SegmentationModelSettings, package="segmentation", section="model"
)
"""
The YAML presets under ``config``, by ``<backend>/<family>/<name>``.

``SegmentationModelLoader.load(SEGMENTATION_PRESETS.load("mask_classification/eomt/coco_panoptic_small_640"))`` is the
shortest way to a model, and ``load_file`` reads an edited copy of a preset.
"""
