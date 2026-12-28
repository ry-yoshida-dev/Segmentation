from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np
from array_type import BoolArray, Int32Array, Int64Array
from image_tools import ImageSize

from ....classes.thing_finder import ThingClassFinder
from .scored_regions import ScoredRegions
from .semantic import SemanticResult


@dataclass(frozen=True, eq=False, kw_only=True)
class PanopticResult(ScoredRegions):
    """
    Segments of one image, given by ``PanopticSegmenter``: one for each object of a thing class, and one for all pixels
    of each stuff class. Segments do not overlap.

    Attributes
    ----------
    segment_map : Int32Array
        Segment of each pixel, a row of the other fields; ``NO_SEGMENT`` where there is none, shape (H, W).

    Raises
    ------
    ValueError
        If the map is not two-dimensional or names a segment that does not exist.
    """

    NO_SEGMENT: ClassVar[int] = -1

    segment_map: Int32Array

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.segment_map.ndim != 2:
            raise ValueError(f"segment_map must have shape (H, W). got {self.segment_map.shape}")
        if self.segment_map.min() < self.NO_SEGMENT or self.segment_map.max() >= len(self):
            raise ValueError(f"segment_map must be in [{self.NO_SEGMENT}, {len(self)}).")

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the image.

        Returns
        -------
        ImageSize
            Size of the map.
        """
        return ImageSize(width=self.segment_map.shape[1], height=self.segment_map.shape[0])

    @property
    def is_thing(self) -> BoolArray:
        """
        Whether each segment is one object, not all pixels of a stuff class.

        Returns
        -------
        BoolArray
            Flags, shape (N,).
        """
        return ThingClassFinder.mask_of(self.class_set)[self.class_indices]

    def pixel_counts(self) -> Int64Array:
        """
        Count the pixels of every segment.

        Returns
        -------
        Int64Array
            Area of each segment in pixels, shape (N,).
        """
        assigned: Int32Array = self.segment_map[self.segment_map != self.NO_SEGMENT]
        return np.bincount(assigned, minlength=len(self)).astype(np.int64)

    def masks(self) -> BoolArray:
        """
        Pixels of every segment as separate masks.

        Returns
        -------
        BoolArray
            Masks, shape (N, H, W).
        """
        rows: Int32Array = np.arange(len(self), dtype=np.int32)
        masks: BoolArray = self.segment_map[np.newaxis] == rows[:, np.newaxis, np.newaxis]
        return masks

    def class_map(self) -> Int32Array:
        """
        Class of every pixel, without telling objects of one class apart.

        Returns
        -------
        Int32Array
            Class indices, ``SemanticResult.NO_CLASS`` where there is no segment, shape (H, W).
        """
        # NO_SEGMENT, -1, reads the entry appended at the end.
        lookup: Int32Array = np.append(self.class_indices, SemanticResult.NO_CLASS).astype(np.int32)
        return lookup[self.segment_map]
