from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from ...tasks import SegmentationTask

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class PixelClassificationFamily(StrEnum):
    """
    Model families the ``pixel_classification`` backend runs, each the architecture a ``transformers`` checkpoint must
    have.

    Attributes
    ----------
    SEGFORMER : str
        SegFormer (Xie et al., 2021), a hierarchical transformer with a light decoder.
    UPERNET : str
        UPerNet (Xiao et al., 2018) with a ConvNeXt or Swin backbone.
    """

    SEGFORMER = "segformer"
    UPERNET = "upernet"

    @property
    def model_class(self) -> type[PreTrainedModel]:
        """
        The ``transformers`` class that loads the weights of the family, importing the models of this family only.

        Returns
        -------
        type[PreTrainedModel]
            Semantic segmentation model of the family.
        """
        match self:
            case PixelClassificationFamily.SEGFORMER:
                from transformers import SegformerForSemanticSegmentation

                return SegformerForSemanticSegmentation
            case PixelClassificationFamily.UPERNET:
                from transformers import UperNetForSemanticSegmentation

                return UperNetForSemanticSegmentation

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs of the model that are used.

        Returns
        -------
        tuple[str, ...]
            The logits of every class at every pixel.
        """
        return ("logits",)

    @property
    def tasks(self) -> frozenset[SegmentationTask]:
        """
        Tasks checkpoints of the family can be trained for.

        Returns
        -------
        frozenset[SegmentationTask]
            Semantic segmentation.
        """
        return frozenset({SegmentationTask.SEMANTIC})
