from dataclasses import dataclass
from typing import ClassVar, override

from ...postprocessing import InstanceDecoder
from ...results import InstanceResult
from ...results.decoded.tensors import InstanceTensors
from ...results.raw import ImagePrediction, PixelPrediction
from ...settings.post_processing import InstancePostProcessing
from ..segmenter import Segmenter
from ..task import SegmentationTask


@dataclass(frozen=True, eq=False)
class InstanceSegmenter(Segmenter[InstancePostProcessing, InstanceTensors, InstanceResult]):
    """
    Finds every object of an image with its mask, with a model trained for instance or panoptic segmentation.
    """

    TASK: ClassVar[SegmentationTask] = SegmentationTask.INSTANCE

    @override
    def _default_post_processing(self) -> InstancePostProcessing:
        return self.model.settings.post_processing.instance

    @override
    def _check(self, post_processing: InstancePostProcessing) -> None:
        InstanceDecoder.selected_classes(self.model.class_set, post_processing)

    @override
    def _decode(self, prediction: ImagePrediction, post_processing: InstancePostProcessing) -> InstanceTensors:
        if isinstance(prediction, PixelPrediction):
            raise ValueError("instance segmentation needs a model that predicts masks, not a class per pixel.")
        return InstanceDecoder.decode(prediction, self.model.class_set, post_processing)

    @override
    def _to_result(self, tensors: InstanceTensors) -> InstanceResult:
        return tensors.to_result()
