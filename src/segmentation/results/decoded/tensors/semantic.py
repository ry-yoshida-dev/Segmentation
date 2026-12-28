from dataclasses import dataclass
from typing import ClassVar

import torch

from ....classes import ClassSet
from ..arrays import SemanticResult


@dataclass(frozen=True, eq=False, kw_only=True)
class SemanticTensors:
    """
    Class of every pixel of one image, on the device that computed it.

    Attributes
    ----------
    class_map : torch.Tensor
        ``int32`` class of each pixel, ``NO_CLASS`` where no class reaches the threshold or the background of the model
        is best, shape (H, W).
    scores : torch.Tensor
        Floating-point score of the best class of each pixel, or of the background where that is best, shape (H, W).
    class_set : ClassSet
        Classes the indices belong to.
    """

    NO_CLASS: ClassVar[int] = SemanticResult.NO_CLASS

    class_map: torch.Tensor
    scores: torch.Tensor
    class_set: ClassSet

    def to_result(self) -> SemanticResult:
        """
        Copy to the host; the arrays share no memory with the tensors, which may be on the CPU already.

        Returns
        -------
        SemanticResult
            The same maps as NumPy arrays.
        """
        return SemanticResult(
            class_map=self.class_map.to("cpu", copy=True).numpy(),
            scores=self.scores.to("cpu", torch.float32, copy=True).numpy(),
            class_set=self.class_set,
        )
