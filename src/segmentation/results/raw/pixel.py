from dataclasses import dataclass

import torch
from image_tools import ImageSize


@dataclass(frozen=True, eq=False, kw_only=True)
class PixelPrediction:
    """
    What a model predicts for one image as a score per class and pixel, from which only semantic results are made.

    Attributes
    ----------
    class_maps : torch.Tensor
        Floating-point score of every class at every pixel, in class set order, at the resolution of the model, shape
        (C + B, h, w). The last B maps, if any, are of outputs that score no class of the class set, such as the
        background a model was trained with; a pixel they win has no class.
    is_softmax_scored : bool
        Whether the maps are logits, whose softmax over all of them gives the score of a pixel, not scores themselves.
    image_size : ImageSize
        Size of the original image, which the maps cover whole.

    Raises
    ------
    ValueError
        If ``class_maps`` is not three-dimensional or holds no class.
    """

    class_maps: torch.Tensor
    is_softmax_scored: bool
    image_size: ImageSize

    def __post_init__(self) -> None:
        if self.class_maps.ndim != 3 or self.class_maps.shape[0] == 0:
            raise ValueError(f"class_maps must have shape (C + B, h, w). got {tuple(self.class_maps.shape)}")
