from dataclasses import dataclass, field

from .instance import InstancePostProcessing
from .panoptic import PanopticPostProcessing
from .semantic import SemanticPostProcessing


@dataclass(frozen=True, kw_only=True)
class PostProcessing:
    """
    The post-processing of each task a model gives results for: the ``post_processing`` section of its settings.

    Each segmenter reads the section of its own task, which a call may replace.

    Attributes
    ----------
    semantic : SemanticPostProcessing
        For ``SemanticSegmenter``.
    instance : InstancePostProcessing
        For ``InstanceSegmenter``.
    panoptic : PanopticPostProcessing
        For ``PanopticSegmenter``.
    """

    semantic: SemanticPostProcessing = field(default_factory=SemanticPostProcessing)
    instance: InstancePostProcessing = field(default_factory=InstancePostProcessing)
    panoptic: PanopticPostProcessing = field(default_factory=PanopticPostProcessing)
