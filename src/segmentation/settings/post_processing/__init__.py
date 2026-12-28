from .collection import PostProcessing
from .instance import InstancePostProcessing
from .panoptic import PanopticPostProcessing
from .semantic import SemanticPostProcessing

__all__ = ["InstancePostProcessing", "PanopticPostProcessing", "PostProcessing", "SemanticPostProcessing"]
