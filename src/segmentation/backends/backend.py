from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mask_classification.model import MaskClassificationModel
    from .pixel_classification.model import PixelClassificationModel


class SegmentationBackend(StrEnum):
    """
    Implementations ``SegmentationModelSettings`` chooses from, each with a folder of its own under ``backends``.

    Models that run through the same code and differ only by checkpoint share one backend; the parameter ``family``
    names the architecture.

    Attributes
    ----------
    MASK_CLASSIFICATION : str
        EoMT, Mask2Former and RF-DETR-Seg in Hugging Face ``transformers``, which predict a set of masks, each with a
        score per class: for every task, except RF-DETR-Seg, which is for instance segmentation.
    PIXEL_CLASSIFICATION : str
        SegFormer and UPerNet in Hugging Face ``transformers``, which score every class at every pixel: for semantic
        segmentation only.
    """

    MASK_CLASSIFICATION = "mask_classification"
    PIXEL_CLASSIFICATION = "pixel_classification"

    @property
    def model_class(self) -> type[MaskClassificationModel] | type[PixelClassificationModel]:
        """
        Model of the backend, importing this backend only.

        Returns
        -------
        type[MaskClassificationModel] | type[PixelClassificationModel]
            The class in the folder of the backend, whose ``load`` takes the settings and a downloader.
        """
        match self:
            case SegmentationBackend.MASK_CLASSIFICATION:
                from .mask_classification.model import MaskClassificationModel

                return MaskClassificationModel
            case SegmentationBackend.PIXEL_CLASSIFICATION:
                from .pixel_classification.model import PixelClassificationModel

                return PixelClassificationModel
