from collections.abc import Sequence

import torch
from image_tools import ImageSize

from ...results.raw import QueryPrediction
from ..checkpoint import InputRow


class WindowMerger:
    """
    Joins the class maps of overlapping windows into those of the image, for EoMT checkpoints of semantic segmentation.

    These checkpoints resize the shorter side of an image to the input and run windows along the longer side. Where
    windows overlap, their class maps are averaged, as the reference implementation does.
    """

    @staticmethod
    def merge(predictions: Sequence[QueryPrediction], windows: Sequence[InputRow]) -> torch.Tensor:
        """
        Join the windows of one image, holding the class maps of one window at a time.

        Parameters
        ----------
        predictions : Sequence[QueryPrediction]
            Prediction of each window, placed in the window; at least one.
        windows : Sequence[InputRow]
            Where each window lies.

        Returns
        -------
        torch.Tensor
            Class maps at the size of the resized image, shape (C + B, H', W').
        """
        size: ImageSize = windows[0].content_size
        is_vertical: bool = size.height > size.width
        class_scores: torch.Tensor = predictions[0].class_scores
        merged: torch.Tensor = class_scores.new_zeros((class_scores.shape[1], size.height, size.width))
        axis: int = 1 if is_vertical else 2
        counts: torch.Tensor = merged.new_zeros(merged.shape[axis])
        for prediction, window in zip(predictions, windows, strict=True):
            maps: torch.Tensor = prediction.to_pixels().class_maps
            start: int = 0 if window.window_start is None else window.window_start
            merged.narrow(axis, start, maps.shape[axis]).add_(maps)
            counts[start : start + maps.shape[axis]] += 1.0
        return merged.div_(counts[:, None] if is_vertical else counts)
