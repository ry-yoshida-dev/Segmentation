from dataclasses import dataclass
from typing import Self

import numpy as np
from array_type import BoolArray, Float64Array, Int32Array, Int64Array

from ..classes import ClassSet
from ..results import InstanceResult, PanopticResult, SemanticResult


@dataclass(frozen=True, eq=False, kw_only=True)
class DrawnRegions:
    """
    What ``SegmentationVisualizer`` draws of a result of any task: masks with a class each.

    Attributes
    ----------
    masks : BoolArray
        Pixels of each region, shape (N, H, W).
    class_indices : Int64Array
        Class of each region, shape (N,).
    class_set : ClassSet
        Classes the indices belong to.
    confidences : Float64Array | None
        Confidence of each region, shape (N,); None for semantic results.
    """

    masks: BoolArray
    class_indices: Int64Array
    class_set: ClassSet
    confidences: Float64Array | None

    @classmethod
    def from_result(cls, result: SemanticResult | InstanceResult | PanopticResult) -> Self:
        """
        Read the regions of a result.

        Parameters
        ----------
        result : SemanticResult | InstanceResult | PanopticResult
            Result of any segmenter.

        Returns
        -------
        Self
            The instances, the segments, or for semantic results the classes that are present, in class order.
        """
        match result:
            case InstanceResult():
                return cls(
                    masks=result.masks,
                    class_indices=result.class_indices,
                    class_set=result.class_set,
                    confidences=result.confidences,
                )
            case PanopticResult():
                return cls(
                    masks=result.masks(),
                    class_indices=result.class_indices,
                    class_set=result.class_set,
                    confidences=result.confidences,
                )
            case SemanticResult():
                present: Int64Array = np.flatnonzero(result.pixel_counts()).astype(np.int64)
                classes: Int32Array = present.astype(np.int32)
                return cls(
                    masks=result.class_map[np.newaxis] == classes[:, np.newaxis, np.newaxis],
                    class_indices=present,
                    class_set=result.class_set,
                    confidences=None,
                )

    def areas(self) -> Int64Array:
        """
        Count the pixels of every region.

        Returns
        -------
        Int64Array
            Areas in pixels, shape (N,).
        """
        return self.masks.sum(axis=(1, 2)).astype(np.int64)

    def label_anchors(self, rows: Int64Array) -> Float64Array:
        """
        Find a pixel of some regions near their centers, where their labels go.

        Parameters
        ----------
        rows : Int64Array
            Regions, none of them empty, shape (M,).

        Returns
        -------
        Float64Array
            The pixel of each region closest to its centroid, which itself may lie outside the region, as (x, y), shape
            (M, 2).
        """
        anchors: Float64Array = np.zeros((len(rows), 2), dtype=np.float64)
        for index, region in enumerate(rows.tolist()):
            y, x = np.nonzero(self.masks[region])
            distances: Float64Array = (y - y.mean()) ** 2 + (x - x.mean()) ** 2
            nearest: int = int(distances.argmin())
            anchors[index] = x[nearest], y[nearest]
        return anchors
