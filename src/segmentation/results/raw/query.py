from dataclasses import dataclass

import torch
from image_tools import ImageSize

from ...utils import MapSlicer
from .mask_placement import MaskPlacement
from .pixel import PixelPrediction


@dataclass(frozen=True, eq=False, kw_only=True)
class QueryPrediction:
    """
    What a model predicts for one image as a set of masks, each with a score per class.

    Attributes
    ----------
    class_scores : torch.Tensor
        Probability of every class for every mask, in class set order, shape (Q, C).
    no_object_scores : torch.Tensor
        Probability that a mask is of no class, shape (Q,); zeros for models that score each class by itself.
    mask_logits : torch.Tensor
        Logits of every mask at the resolution of the model, shape (Q, h, w).
    is_mask_scored : bool
        Whether the confidence of an instance is its class score times the mean probability inside its mask, as in the
        evaluation of EoMT and Mask2Former, instead of the class score alone.
    placement : MaskPlacement
        Where the masks lie in the image.

    Raises
    ------
    ValueError
        If the shapes do not agree.
    """

    class_scores: torch.Tensor
    no_object_scores: torch.Tensor
    mask_logits: torch.Tensor
    is_mask_scored: bool
    placement: MaskPlacement

    def __post_init__(self) -> None:
        count: int = self.mask_logits.shape[0]
        if (
            self.mask_logits.ndim != 3
            or self.class_scores.ndim != 2
            or self.class_scores.shape[0] != count
            or self.no_object_scores.shape != (count,)
        ):
            raise ValueError(
                "class_scores (Q, C), no_object_scores (Q,) and mask_logits (Q, h, w) must agree. got "
                + f"{tuple(self.class_scores.shape)}, {tuple(self.no_object_scores.shape)} and "
                + f"{tuple(self.mask_logits.shape)}"
            )

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the original image.

        Returns
        -------
        ImageSize
            ``placement.image_size``.
        """
        return self.placement.image_size

    def to_pixels(self) -> PixelPrediction:
        """
        Score every class at every pixel: the sum over the masks of class score times mask probability.

        Returns
        -------
        PixelPrediction
            Class maps at the resolution of the resized image.
        """
        size: ImageSize = (
            self.placement.input_size
            if self.placement.input_size is not None
            else ImageSize(width=self.mask_logits.shape[2], height=self.mask_logits.shape[1])
        )
        parts: list[torch.Tensor] = [
            torch.einsum(
                "qc,qhw->chw",
                self.class_scores[rows],
                self.placement.to_content(self.mask_logits[rows]).sigmoid(),
            )
            for rows in MapSlicer.slices(self.mask_logits.shape[0], size)
        ]
        return PixelPrediction(
            class_maps=torch.stack(parts).sum(dim=0), is_softmax_scored=False, image_size=self.image_size
        )
