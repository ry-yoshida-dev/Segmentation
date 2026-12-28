from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import BoolArray, Float32Array, Int32Array, Int64Array
from image_tools import ImageSize

from ....classes import ClassSet


@dataclass(frozen=True, eq=False, kw_only=True)
class SemanticResult:
    """
    Class of every pixel of one image, given by ``SemanticSegmenter``.

    Attributes
    ----------
    class_map : Int32Array
        Class of each pixel, indexing ``class_set``; ``NO_CLASS`` where no class reaches the threshold or the
        background of the model is best, shape (H, W).
    scores : Float32Array
        Score of the best class of each pixel, or of the background where that is best, also where it is below the
        threshold; not a number where the model gave none, shape (H, W).
    class_set : ClassSet
        Classes the indices belong to.

    Raises
    ------
    ValueError
        If the shapes disagree or a class index is outside the class set.
    """

    NO_CLASS: ClassVar[int] = -1

    class_map: Int32Array
    scores: Float32Array
    class_set: ClassSet

    def __post_init__(self) -> None:
        if self.class_map.ndim != 2 or self.scores.shape != self.class_map.shape:
            raise ValueError(
                f"class_map and scores must have one shape (H, W). got {self.class_map.shape} and {self.scores.shape}"
            )
        if self.class_map.min() < self.NO_CLASS or self.class_map.max() >= len(self.class_set):
            raise ValueError(f"class_map must be in [{self.NO_CLASS}, {len(self.class_set)}).")

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the image.

        Returns
        -------
        ImageSize
            Size of the maps.
        """
        return ImageSize(width=self.class_map.shape[1], height=self.class_map.shape[0])

    def pixel_counts(self) -> Int64Array:
        """
        Count the pixels of every class.

        Returns
        -------
        Int64Array
            Pixels of each class in index order, zero for absent classes, shape (C,).
        """
        assigned: Int32Array = self.class_map[self.class_map != self.NO_CLASS]
        return np.bincount(assigned, minlength=len(self.class_set)).astype(np.int64)

    def mask_of(self, class_name: str) -> BoolArray:
        """
        Find the pixels of one class.

        Parameters
        ----------
        class_name : str
            Name or alias of the class.

        Returns
        -------
        BoolArray
            Mask, shape (H, W).

        Raises
        ------
        KeyError
            If the name matches no class.
        """
        mask: BoolArray = self.class_map == self.class_set.indices_of([class_name])[0]
        return mask
