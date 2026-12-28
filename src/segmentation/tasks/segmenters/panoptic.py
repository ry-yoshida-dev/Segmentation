from dataclasses import dataclass
from typing import ClassVar, override

from ...postprocessing import PanopticDecoder
from ...results import PanopticResult
from ...results.decoded.tensors import PanopticTensors
from ...results.raw import ImagePrediction, PixelPrediction
from ...settings.post_processing import PanopticPostProcessing
from ..segmenter import Segmenter
from ..task import SegmentationTask


@dataclass(frozen=True, eq=False)
class PanopticSegmenter(Segmenter[PanopticPostProcessing, PanopticTensors, PanopticResult]):
    """
    Divides an image into segments, one per object and one per stuff class, with a model trained for panoptic
    segmentation.
    """

    TASK: ClassVar[SegmentationTask] = SegmentationTask.PANOPTIC

    @override
    def _default_post_processing(self) -> PanopticPostProcessing:
        return self.model.settings.post_processing.panoptic

    @override
    def _decode(self, prediction: ImagePrediction, post_processing: PanopticPostProcessing) -> PanopticTensors:
        if isinstance(prediction, PixelPrediction):
            raise ValueError("panoptic segmentation needs a model that predicts masks, not a class per pixel.")
        return PanopticDecoder.decode(prediction, self.model.class_set, post_processing)

    @override
    def _to_result(self, tensors: PanopticTensors) -> PanopticResult:
        return tensors.to_result()
