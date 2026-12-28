from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import override

import torch
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import DeviceConstant
from model_downloader import ModelDownloader
from PIL import Image

from ...results.raw import ImagePrediction, PixelPrediction
from ...settings.model import SegmentationModelSettings
from ..checkpoint import SegmentationCheckpoint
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
    _class_columns: DeviceConstant = field(init=False, repr=False)

    def __post_init__(self) -> None:
        columns: DeviceConstant = DeviceConstant(self.checkpoint.label_columns.column_of_class)
        object.__setattr__(self, "_class_columns", columns)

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
    def predict(
        self, images: Sequence[Image.Image] | Sequence[torch.Tensor], image_sizes: Sequence[ImageSize]
    ) -> list[ImagePrediction]:
        (output_name,) = self.family.output_names
        columns: torch.Tensor = self._class_columns.on(self.device, torch.int64)
        return [
            PixelPrediction(
                class_maps=rows[0].values[output_name][columns], is_softmax_scored=True, image_size=image_size
            )
            for rows, image_size in zip(
                self.checkpoint.run(images, self.settings.execution.batch_size), image_sizes, strict=True
            )
        ]
