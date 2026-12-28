from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import override

import torch
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import DeviceConstant
from model_downloader import ModelDownloader
from PIL import Image

from ...results.raw import ImagePrediction, MaskPlacement, PixelPrediction, QueryPrediction
from ...settings.model import SegmentationModelSettings
from ..checkpoint import InputRow, PixelBatch, RowOutputs, SegmentationCheckpoint
from ..model import SegmentationModel
from .family import MaskClassificationFamily
from .parameters import MaskClassificationParameters
from .window_merger import WindowMerger


@dataclass(frozen=True, eq=False, kw_only=True)
class MaskClassificationModel(SegmentationModel):
    """
    Model of the ``mask_classification`` backend: a checkpoint of any ``MaskClassificationFamily``, or its export.

    Attributes
    ----------
    checkpoint : SegmentationCheckpoint
        Image processor and network.
    family : MaskClassificationFamily
        Family of the checkpoint, which decides how its outputs are read.
    """

    checkpoint: SegmentationCheckpoint
    family: MaskClassificationFamily
    _columns: DeviceConstant = field(init=False, repr=False)

    def __post_init__(self) -> None:
        columns: DeviceConstant = DeviceConstant(self.checkpoint.label_columns.decoded_order)
        object.__setattr__(self, "_columns", columns)

    @classmethod
    def load(cls, settings: SegmentationModelSettings, model_downloader: ModelDownloader) -> "MaskClassificationModel":
        """
        Load the checkpoint or export ``settings.weights`` names.

        Parameters
        ----------
        settings : SegmentationModelSettings
            Settings with ``backend: mask_classification``.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        MaskClassificationModel
            Loaded model.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the parameters are invalid or ``SegmentationCheckpoint.load`` rejects the checkpoint.
        OSError
            If the checkpoint cannot be found.
        """
        parameters: MaskClassificationParameters = DataclassInitializer.build(
            MaskClassificationParameters, settings.parameters
        )
        checkpoint: SegmentationCheckpoint = SegmentationCheckpoint.load(
            settings, parameters.family, model_downloader, parameters.stuff_class_names
        )
        return cls(
            settings=settings,
            class_set=checkpoint.label_columns.class_set,
            license=checkpoint.license,
            checkpoint=checkpoint,
            family=parameters.family,
        )

    @property
    @override
    def device(self) -> torch.device:
        """
        Device of the network.

        Returns
        -------
        torch.device
            Where the images are resized and the predictions are left.
        """
        return self.checkpoint.runtime.tensor_device

    @override
    def check_image_size(self, image_size: ImageSize) -> None:
        PixelBatch.check_image_size(self.checkpoint.processor, image_size)

    @override
    def predict(
        self, images: Sequence[Image.Image] | Sequence[torch.Tensor], image_sizes: Sequence[ImageSize]
    ) -> Iterable[ImagePrediction]:
        rows_of_image: list[list[RowOutputs]] = self.checkpoint.run(images, self.settings.execution.batch_size)
        return (
            self._query_prediction(rows[0], image_size)
            if rows[0].row.window_start is None
            else self._merged_prediction(rows, image_size)
            for rows, image_size in zip(rows_of_image, image_sizes, strict=True)
        )

    def _merged_prediction(self, windows: list[RowOutputs], image_size: ImageSize) -> PixelPrediction:
        return PixelPrediction(
            class_maps=WindowMerger.merge(
                [self._query_prediction(window, window.row.input_size) for window in windows],
                [window.row for window in windows],
            ),
            is_softmax_scored=False,
            image_size=image_size,
        )

    def _query_prediction(self, outputs: RowOutputs, image_size: ImageSize) -> QueryPrediction:
        row: InputRow = outputs.row
        logits: torch.Tensor = outputs.values[self.family.class_output]
        columns: torch.Tensor = self._columns.on(logits.device, torch.int64)
        is_softmax_scored: bool = self.family.is_softmax_scored
        scores: torch.Tensor = logits.softmax(dim=1) if is_softmax_scored else logits.sigmoid()
        # RF-DETR resizes masks to the image at once, unless there is padding to cut off, and scores an instance by its
        # class alone.
        is_resized_to_input: bool = is_softmax_scored or row.is_padded
        return QueryPrediction(
            class_scores=scores[:, columns],
            no_object_scores=scores[:, -1] if is_softmax_scored else scores.new_zeros(scores.shape[0]),
            mask_logits=outputs.values[self.family.mask_output],
            is_mask_scored=is_softmax_scored,
            placement=MaskPlacement(
                image_size=image_size,
                input_size=row.input_size if is_resized_to_input else None,
                content_size=row.content_size if row.is_padded else None,
            ),
        )
