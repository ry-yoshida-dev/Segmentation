from dataclasses import dataclass
from typing import Self

import numpy as np
import torch
from image_tools import ImageSize

from ....classes import ClassSet
from ..arrays import InstanceResult


@dataclass(frozen=True, eq=False, kw_only=True)
class InstanceTensors:
    """
    Objects of one image, on the device that computed them, by descending confidence.

    Attributes
    ----------
    masks : torch.Tensor
        Boolean mask of each instance, none of them empty, shape (N, H, W).
    confidences : torch.Tensor
        Floating-point confidence of each instance, shape (N,).
    class_indices : torch.Tensor
        ``int64`` class of each instance, shape (N,).
    class_set : ClassSet
        Classes the indices belong to.
    """

    masks: torch.Tensor
    confidences: torch.Tensor
    class_indices: torch.Tensor
    class_set: ClassSet

    @classmethod
    def empty(cls, image_size: ImageSize, class_set: ClassSet, device: torch.device) -> Self:
        """
        Build the result of an image without instances.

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
            Tensors with no row.
        """
        return cls(
            masks=torch.zeros((0, image_size.height, image_size.width), dtype=torch.bool, device=device),
            confidences=torch.zeros(0, device=device),
            class_indices=torch.zeros(0, dtype=torch.int64, device=device),
            class_set=class_set,
        )

    def to_result(self) -> InstanceResult:
        """
        Copy to the host; the arrays share no memory with the tensors, which may be on the CPU already.

        Returns
        -------
        InstanceResult
            The same instances as NumPy arrays.
        """
        return InstanceResult(
            masks=self.masks.to("cpu", copy=True).numpy(),
            confidences=self.confidences.float().cpu().numpy().astype(np.float64),
            class_indices=self.class_indices.to("cpu", copy=True).numpy(),
            class_set=self.class_set,
        )
