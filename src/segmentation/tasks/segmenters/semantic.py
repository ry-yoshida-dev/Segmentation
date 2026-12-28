from dataclasses import dataclass
from typing import ClassVar, override

from ...postprocessing import SemanticDecoder
from ...results import SemanticResult
from ...results.decoded.tensors import SemanticTensors
from ...results.raw import ImagePrediction
from ...settings.post_processing import SemanticPostProcessing
from ..segmenter import Segmenter
from ..task import SegmentationTask


@dataclass(frozen=True, eq=False)
class SemanticSegmenter(Segmenter[SemanticPostProcessing, SemanticTensors, SemanticResult]):
    """
    Gives every pixel of an image a class, with a model trained for semantic or panoptic segmentation.
    """

    TASK: ClassVar[SegmentationTask] = SegmentationTask.SEMANTIC

    @override
    def _default_post_processing(self) -> SemanticPostProcessing:
        return self.model.settings.post_processing.semantic

    @override
    def _decode(self, prediction: ImagePrediction, post_processing: SemanticPostProcessing) -> SemanticTensors:
        return SemanticDecoder.decode(prediction, self.model.class_set, post_processing)

    @override
    def _to_result(self, tensors: SemanticTensors) -> SemanticResult:
        return tensors.to_result()
