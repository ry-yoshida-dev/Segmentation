from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from ...tasks import SegmentationTask

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class MaskClassificationFamily(StrEnum):
    """
    Model families the ``mask_classification`` backend runs, each the architecture a ``transformers`` checkpoint must
    have.

    In every family each query yields one mask and a score per class, so one implementation runs them all.

    Attributes
    ----------
    EOMT : str
        EoMT (Kerssies et al., 2025), a plain ViT with a DINOv2 backbone, without a separate decoder.
    EOMT_DINOV3 : str
        EoMT with a DINOv3 backbone.
    MASK2FORMER : str
        Mask2Former (Cheng et al., 2022) with a Swin backbone.
    RF_DETR : str
        RF-DETR-Seg (Robinson et al., 2025), real-time, for instance segmentation only.
    """

    EOMT = "eomt"
    EOMT_DINOV3 = "eomt_dinov3"
    MASK2FORMER = "mask2former"
    RF_DETR = "rf_detr"

    @property
    def model_class(self) -> type[PreTrainedModel]:
        """
        The ``transformers`` class that loads the weights of the family, importing the models of this family only.

        Returns
        -------
        type[PreTrainedModel]
            Segmentation model of the family.
        """
        match self:
            case MaskClassificationFamily.EOMT:
                from transformers import EomtForUniversalSegmentation

                return EomtForUniversalSegmentation
            case MaskClassificationFamily.EOMT_DINOV3:
                from transformers import EomtDinov3ForUniversalSegmentation

                return EomtDinov3ForUniversalSegmentation
            case MaskClassificationFamily.MASK2FORMER:
                from transformers import Mask2FormerForUniversalSegmentation

                return Mask2FormerForUniversalSegmentation
            case MaskClassificationFamily.RF_DETR:
                from transformers import RfDetrForInstanceSegmentation

                return RfDetrForInstanceSegmentation

    @property
    def class_output(self) -> str:
        """
        Output holding the class logits of every query.

        Returns
        -------
        str
            Name in the output of the ``transformers`` model.
        """
        return "logits" if self is MaskClassificationFamily.RF_DETR else "class_queries_logits"

    @property
    def mask_output(self) -> str:
        """
        Output holding the mask logits of every query.

        Returns
        -------
        str
            Name in the output of the ``transformers`` model.
        """
        return "pred_masks" if self is MaskClassificationFamily.RF_DETR else "masks_queries_logits"

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs of the model that are used.

        Returns
        -------
        tuple[str, ...]
            ``class_output`` and ``mask_output``.
        """
        return (self.class_output, self.mask_output)

    @property
    def is_softmax_scored(self) -> bool:
        """
        Whether classes are scored by a softmax with a trailing no-object class, not by a sigmoid each.

        Returns
        -------
        bool
            False for RF-DETR.
        """
        return self is not MaskClassificationFamily.RF_DETR

    @property
    def tasks(self) -> frozenset[SegmentationTask]:
        """
        Tasks checkpoints of the family can be trained for.

        Returns
        -------
        frozenset[SegmentationTask]
            Instance segmentation for RF-DETR, else every task.
        """
        if self is MaskClassificationFamily.RF_DETR:
            return frozenset({SegmentationTask.INSTANCE})
        return frozenset(SegmentationTask)
