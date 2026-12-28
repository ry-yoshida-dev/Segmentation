from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
import torch
from image_tools import ImageSize

from ....classes import ClassSet
from ..arrays import PanopticResult


@dataclass(frozen=True, eq=False, kw_only=True)
class PanopticTensors:
    """
    Segments of one image, on the device that computed them.

    Attributes
    ----------
    segment_map : torch.Tensor
        ``int32`` segment of each pixel, a row of the other fields, ``NO_SEGMENT`` where there is none, shape (H, W).
    confidences : torch.Tensor
        Floating-point confidence of each segment, shape (N,); that of the first mask for a stuff class of several.
    class_indices : torch.Tensor
        ``int64`` class of each segment, shape (N,).
    class_set : ClassSet
        Classes the indices belong to.
    """

    NO_SEGMENT: ClassVar[int] = PanopticResult.NO_SEGMENT

    segment_map: torch.Tensor
    confidences: torch.Tensor
    class_indices: torch.Tensor
    class_set: ClassSet

    @classmethod
    def empty(cls, image_size: ImageSize, class_set: ClassSet, device: torch.device) -> Self:
        """
        Build the result of an image without segments.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image.
        class_set : ClassSet
            Classes of the model.
        device : torch.device
            Device of the tensors.

        Returns
        -------
        Self
            Map of ``NO_SEGMENT``, and no row.
        """
        return cls(
            segment_map=torch.full(
                (image_size.height, image_size.width), cls.NO_SEGMENT, dtype=torch.int32, device=device
            ),
            confidences=torch.zeros(0, device=device),
            class_indices=torch.zeros(0, dtype=torch.int64, device=device),
            class_set=class_set,
        )

    def to_result(self) -> PanopticResult:
        """
        Copy to the host; the arrays share no memory with the tensors, which may be on the CPU already.

        Returns
        -------
        PanopticResult
            The same segments as NumPy arrays.
        """
        return PanopticResult(
            segment_map=self.segment_map.to("cpu", copy=True).numpy(),
            confidences=self.confidences.float().cpu().numpy().astype(np.float64),
            class_indices=self.class_indices.to("cpu", copy=True).numpy(),
            class_set=self.class_set,
        )
