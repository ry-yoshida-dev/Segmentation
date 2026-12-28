from dataclasses import dataclass, replace
from functools import cached_property
from typing import Self, override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_tools import ImageSize

from .scored_regions import ScoredRegions


@dataclass(frozen=True, eq=False, kw_only=True)
class InstanceResult(ScoredRegions):
    """
    Objects of one image, given by ``InstanceSegmenter`` by descending confidence.

    Attributes
    ----------
    masks : BoolArray
        Pixels of each instance, none of them empty, shape (N, H, W). Masks may overlap.

    Raises
    ------
    ValueError
        If the masks do not match the other fields, or one is empty.
    """

    masks: BoolArray

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.masks.ndim != 3 or self.masks.shape[0] != len(self):
            raise ValueError(f"masks must have shape ({len(self)}, H, W). got {self.masks.shape}")
        if not self.masks.any(axis=(1, 2)).all():
            raise ValueError("masks must not be empty.")

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the image.

        Returns
        -------
        ImageSize
            Size of the masks.
        """
        return ImageSize(width=self.masks.shape[2], height=self.masks.shape[1])

    @cached_property
    def xyxy(self) -> Float64Array:
        """
        Bounding box of each mask.

        Returns
        -------
        Float64Array
            Corners in continuous pixel coordinates, where a mask of the whole image has the box ``(0, 0, W, H)``,
            shape (N, 4).
        """
        is_column_filled: BoolArray = self.masks.any(axis=1)
        is_row_filled: BoolArray = self.masks.any(axis=2)
        return np.stack(
            [
                is_column_filled.argmax(axis=1),
                is_row_filled.argmax(axis=1),
                self.masks.shape[2] - is_column_filled[:, ::-1].argmax(axis=1),
                self.masks.shape[1] - is_row_filled[:, ::-1].argmax(axis=1),
            ],
            axis=1,
        ).astype(np.float64)

    def pixel_counts(self) -> Int64Array:
        """
        Count the pixels of every instance.

        Returns
        -------
        Int64Array
            Area of each mask in pixels, shape (N,).
        """
        return self.masks.sum(axis=(1, 2)).astype(np.int64)

    def select(self, rows: Int64Array | BoolArray) -> Self:
        """
        Keep some instances.

        Parameters
        ----------
        rows : Int64Array | BoolArray
            Rows to keep, in the order wanted, or a mask of shape (N,).

        Returns
        -------
        Self
            Result of these instances.

        Raises
        ------
        IndexError
            If a row is not in ``[0, N)``, negative ones included, or a mask has another length.
        """
        if rows.dtype != np.bool_ and np.any((rows < 0) | (rows >= len(self))):
            raise IndexError(f"rows must be in [0, {len(self)}). got {rows}")
        return replace(
            self,
            masks=self.masks[rows],
            confidences=self.confidences[rows],
            class_indices=self.class_indices[rows],
        )
