from collections.abc import Sequence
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
from ...tasks import SegmentationTask
from ..checkpoint import RowOutputs, SegmentationCheckpoint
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
    _class_columns: DeviceConstant = field(init=False, repr=False)
    _unused_columns: DeviceConstant = field(init=False, repr=False)

    def __post_init__(self) -> None:
        columns: DeviceConstant = DeviceConstant(self.checkpoint.label_columns.column_of_class)
        object.__setattr__(self, "_class_columns", columns)
        unused: DeviceConstant = DeviceConstant(self.checkpoint.label_columns.unused_columns)
        object.__setattr__(self, "_unused_columns", unused)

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
            If the parameters are invalid, ``SegmentationCheckpoint.load`` rejects the checkpoint, or its image
            processor splits images into windows, whose masks cannot be joined, for another task than semantic
            segmentation.
        OSError
            If the checkpoint cannot be found.
        """
        parameters: MaskClassificationParameters = DataclassInitializer.build(
            MaskClassificationParameters, settings.parameters
        )
        checkpoint: SegmentationCheckpoint = SegmentationCheckpoint.load(
            settings, parameters.family, model_downloader, parameters.stuff_class_names
        )
        is_split: bool = bool(getattr(checkpoint.processor, "do_split_image", False))
        if is_split and settings.task is not SegmentationTask.SEMANTIC:
            raise ValueError(f"a checkpoint that splits images into windows is for semantic, not {settings.task}.")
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
        rows_of_image: list[list[RowOutputs]] = self.checkpoint.run(images, self.settings.execution.batch_size)
        return [
            self._query_prediction(rows[0], image_size)
            if rows[0].row.window_start is None
            else self._merged_prediction(rows, image_size)
            for rows, image_size in zip(rows_of_image, image_sizes, strict=True)
        ]

    def _merged_prediction(self, windows: list[RowOutputs], image_size: ImageSize) -> PixelPrediction:
        class_maps: list[torch.Tensor] = [
            self._query_prediction(window, window.row.input_size).to_pixels().class_maps for window in windows
        ]
        return PixelPrediction(
            class_maps=WindowMerger.merge(class_maps, [window.row for window in windows]),
            is_softmax_scored=False,
            image_size=image_size,
        )

    def _query_prediction(self, outputs: RowOutputs, image_size: ImageSize) -> QueryPrediction:
        logits: torch.Tensor = outputs.values[self.family.class_output]
        columns: torch.Tensor = self._class_columns.on(logits.device, torch.int64)
        mask_logits: torch.Tensor = outputs.values[self.family.mask_output]
        if not self.family.is_softmax_scored:
            # RF-DETR resizes masks to the image at once and scores an instance by its class alone.
            return QueryPrediction(
                class_scores=logits[:, columns].sigmoid(),
                no_object_scores=logits.new_zeros(logits.shape[0]),
                mask_logits=mask_logits,
                is_mask_scored=False,
                placement=MaskPlacement(image_size=image_size),
            )
        probabilities: torch.Tensor = logits.softmax(dim=1)
        # A checkpoint trained with placeholder columns means no class by them, as by the trailing no-object column.
        unused: torch.Tensor = self._unused_columns.on(logits.device, torch.int64)
        is_window: bool = outputs.row.window_start is not None
        return QueryPrediction(
            class_scores=probabilities[:, columns],
            no_object_scores=torch.cat([probabilities[:, unused], probabilities[:, -1:]], dim=1).amax(dim=1),
            mask_logits=mask_logits,
            is_mask_scored=True,
            placement=MaskPlacement(
                image_size=image_size,
                input_size=outputs.row.input_size,
                content_size=None if is_window else outputs.row.content_size,
            ),
        )
