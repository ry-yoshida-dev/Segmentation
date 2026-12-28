"""
Supervised semantic, instance and panoptic segmentation behind one interface, with classes mapped onto the class sets of
public datasets.

Class sets, the weights catalog, the backend and task names, post-processing settings and NumPy result types import
without ``torch``; the names that need it (settings, models, their loader, segmenters, presets, configuration files and
device-resident results) and the visualization names, which need OpenCV through ``image_drawing``, are imported on first
access. How a model runs is in ``inference_engine``.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .backends import SegmentationBackend
from .backends.weights import SEGMENTATION_WEIGHTS
from .classes import (
    ClassSet,
    CustomClass,
    CustomClasses,
    DatasetClassSet,
)
from .results import InstanceResult, PanopticResult, SemanticResult
from .settings.post_processing import (
    InstancePostProcessing,
    PanopticPostProcessing,
    PostProcessing,
    SemanticPostProcessing,
)
from .tasks import SegmentationTask

if TYPE_CHECKING:
    from .backends.loader import SegmentationModelLoader
    from .backends.model import SegmentationModel
    from .export import SegmentationExporter
    from .results.decoded.tensors import InstanceTensors, PanopticTensors, SemanticTensors
    from .settings.config_file import SegmentationConfig
    from .settings.model import SegmentationModelSettings
    from .settings.presets import SEGMENTATION_PRESETS
    from .tasks.segmenters import InstanceSegmenter, PanopticSegmenter, SemanticSegmenter
    from .visualization import (
        ColorMode,
        LabelFormat,
        SegmentationStyle,
        SegmentationVisualizer,
        VisualizerConfig,
    )

_LAZY_MODULES: dict[str, str] = {
    "SegmentationModelLoader": f"{__name__}.backends.loader",
    "SegmentationModel": f"{__name__}.backends.model",
    "SegmentationExporter": f"{__name__}.export",
    "InstanceTensors": f"{__name__}.results.decoded.tensors",
    "PanopticTensors": f"{__name__}.results.decoded.tensors",
    "SemanticTensors": f"{__name__}.results.decoded.tensors",
    "SegmentationConfig": f"{__name__}.settings.config_file",
    "SegmentationModelSettings": f"{__name__}.settings.model",
    "SEGMENTATION_PRESETS": f"{__name__}.settings.presets",
    "InstanceSegmenter": f"{__name__}.tasks.segmenters",
    "PanopticSegmenter": f"{__name__}.tasks.segmenters",
    "SemanticSegmenter": f"{__name__}.tasks.segmenters",
    "ColorMode": f"{__name__}.visualization",
    "LabelFormat": f"{__name__}.visualization",
    "SegmentationStyle": f"{__name__}.visualization",
    "SegmentationVisualizer": f"{__name__}.visualization",
    "VisualizerConfig": f"{__name__}.visualization",
}


def __getattr__(name: str) -> object:
    if name not in _LAZY_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY_MODULES[name]), name)


__all__ = [
    "SEGMENTATION_PRESETS",
    "SEGMENTATION_WEIGHTS",
    "ClassSet",
    "ColorMode",
    "CustomClass",
    "CustomClasses",
    "DatasetClassSet",
    "InstancePostProcessing",
    "InstanceResult",
    "InstanceSegmenter",
    "InstanceTensors",
    "LabelFormat",
    "PanopticPostProcessing",
    "PanopticResult",
    "PanopticSegmenter",
    "PanopticTensors",
    "PostProcessing",
    "SegmentationBackend",
    "SegmentationConfig",
    "SegmentationExporter",
    "SegmentationModel",
    "SegmentationModelLoader",
    "SegmentationModelSettings",
    "SegmentationStyle",
    "SegmentationTask",
    "SegmentationVisualizer",
    "SemanticPostProcessing",
    "SemanticResult",
    "SemanticSegmenter",
    "SemanticTensors",
    "VisualizerConfig",
]
