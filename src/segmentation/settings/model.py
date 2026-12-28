from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ..backends import SegmentationBackend
from ..classes import DatasetClassSet
from ..tasks import SegmentationTask
from .post_processing import PostProcessing


@dataclass(frozen=True, kw_only=True)
class SegmentationModelSettings:
    """
    Everything needed to load and run a segmentation model: the ``model`` section of a configuration.

    ``backend`` chooses the implementation and ``parameters`` holds what only that backend needs, such as
    ``{family: eomt}``. Every other field means the same for every backend. ``SegmentationModelLoader`` loads the model,
    checking the settings against the backend.

    Attributes
    ----------
    backend : SegmentationBackend
        Implementation that runs the model, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; missing ones take their defaults, and
        ``SegmentationModelLoader`` checks them.
    weights : WeightsSettings
        Which weights to load: those of ``SEGMENTATION_WEIGHTS``, downloaded at their pinned version and verified, a
        local checkpoint directory or another Hub repository. For an export, ``name`` is its directory and ``license``
        that of the weights it was made from.
    task : SegmentationTask
        Task the weights were trained for, which checkpoints do not say. A ``panoptic`` model also gives semantic and
        instance results.
    dataset_class_set : DatasetClassSet | None
        Classes of a public dataset the model was trained on, in which results are reported; None is for models trained
        on other classes, whose names come from the weights.
    post_processing : PostProcessing
        Thresholds and classes, for each task.
    execution : RuntimeSettings
        How the model runs: device, precision, images per forward pass, and PyTorch, ONNX Runtime or Triton.
    """

    backend: SegmentationBackend
    parameters: dict[str, object | None] = field(default_factory=dict, hash=False)
    weights: WeightsSettings
    task: SegmentationTask
    dataset_class_set: DatasetClassSet | None = None
    post_processing: PostProcessing = field(default_factory=PostProcessing)
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
