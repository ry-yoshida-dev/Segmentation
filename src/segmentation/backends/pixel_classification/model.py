from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import override

import torch
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import DeviceConstant
from model_downloader import ModelDownloader
from PIL import Image

from ...results.raw import ImagePrediction, MaskPlacement, PixelPrediction
from ...settings.model import SegmentationModelSettings
from ..checkpoint import InputRow, PixelBatch, RowOutputs, SegmentationCheckpoint
from ..model import SegmentationModel
from .family import PixelClassificationFamily
from .parameters import PixelClassificationParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class PixelClassificationModel(SegmentationModel):
    """
    Model of the ``pixel_classification`` backend: a checkpoint of any ``PixelClassificationFamily``, or its export.

    Attributes
    ----------
    checkpoint : SegmentationCheckpoint
        Image processor and network.
    family : PixelClassificationFamily
        Family of the checkpoint, which names the output that is read.
    """

    checkpoint: SegmentationCheckpoint
    family: PixelClassificationFamily
    _columns: DeviceConstant = field(init=False, repr=False)

    def __post_init__(self) -> None:
        columns: DeviceConstant = DeviceConstant(self.checkpoint.label_columns.decoded_order)
        object.__setattr__(self, "_columns", columns)

    @classmethod
    def load(cls, settings: SegmentationModelSettings, model_downloader: ModelDownloader) -> "PixelClassificationModel":
        """
        Load the checkpoint or export ``settings.weights`` names.

        Parameters
        ----------
        settings : SegmentationModelSettings
            Settings with ``backend: pixel_classification``.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        PixelClassificationModel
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
        parameters: PixelClassificationParameters = DataclassInitializer.build(
            PixelClassificationParameters, settings.parameters
        )
        checkpoint: SegmentationCheckpoint = SegmentationCheckpoint.load(settings, parameters.family, model_downloader)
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
            self._pixel_prediction(outputs, image_size)
            for (outputs,), image_size in zip(rows_of_image, image_sizes, strict=True)
        )

    def _pixel_prediction(self, outputs: RowOutputs, image_size: ImageSize) -> PixelPrediction:
        row: InputRow = outputs.row
        (output_name,) = self.family.output_names
        logits: torch.Tensor = outputs.values[output_name]
        class_maps: torch.Tensor = logits[self._columns.on(logits.device, torch.int64)]
        if row.is_padded:
            placement: MaskPlacement = MaskPlacement(
                image_size=image_size, input_size=row.input_size, content_size=row.content_size
            )
            class_maps = placement.to_content(class_maps)
        return PixelPrediction(class_maps=class_maps, is_softmax_scored=True, image_size=image_size)
