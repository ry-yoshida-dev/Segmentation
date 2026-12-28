from collections.abc import Sequence

import torch
from image_tools import ImageSize

from ..checkpoint import InputRow


class WindowMerger:
    """
    Joins the class maps of overlapping windows into those of the image, for EoMT checkpoints of semantic segmentation.

    These checkpoints resize the shorter side of an image to the input and run windows along the longer side. Where
    windows overlap, their class maps are averaged, as the reference implementation does.
    """

    @staticmethod
    def merge(class_maps: Sequence[torch.Tensor], windows: Sequence[InputRow]) -> torch.Tensor:
        """
        Join the windows of one image.

        Parameters
        ----------
        class_maps : Sequence[torch.Tensor]
            Class maps of each window at the size of the window, shape (C, h, w).
        windows : Sequence[InputRow]
            Where each window lies.

        Returns
        -------
        torch.Tensor
            Class maps at the size of the resized image, shape (C, H', W').
        """
        size: ImageSize = windows[0].content_size
        is_vertical: bool = size.height > size.width
        merged: torch.Tensor = class_maps[0].new_zeros((class_maps[0].shape[0], size.height, size.width))
        axis: int = 1 if is_vertical else 2
        counts: torch.Tensor = merged.new_zeros(merged.shape[axis])
        for maps, window in zip(class_maps, windows, strict=True):
            start: int = 0 if window.window_start is None else window.window_start
            merged.narrow(axis, start, maps.shape[axis]).add_(maps)
            counts[start : start + maps.shape[axis]] += 1.0
        return merged.div_(counts[:, None] if is_vertical else counts)
