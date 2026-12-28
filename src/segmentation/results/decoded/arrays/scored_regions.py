from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array

from ....classes import ClassSet


@dataclass(frozen=True, eq=False, kw_only=True)
class ScoredRegions:
    """
    Regions of one image with a class and a confidence each: what ``InstanceResult`` and ``PanopticResult`` share.

    Attributes
    ----------
    confidences : Float64Array
        Confidence of each region in ``[0, 1]``, shape (N,).
    class_indices : Int64Array
        Class of each region, indexing ``class_set``, shape (N,).
    class_set : ClassSet
        Classes the indices belong to.

    Raises
    ------
    ValueError
        If the shapes disagree or a class index is outside the class set.
    """

    confidences: Float64Array
    class_indices: Int64Array
    class_set: ClassSet

    def __post_init__(self) -> None:
        if self.confidences.ndim != 1 or self.class_indices.shape != self.confidences.shape:
            raise ValueError(
                f"confidences and class_indices must have one shape (N,). got {self.confidences.shape} and "
                + f"{self.class_indices.shape}"
            )
        if len(self) and (self.class_indices.min() < 0 or self.class_indices.max() >= len(self.class_set)):
            raise ValueError(f"class_indices must be in [0, {len(self.class_set)}). got {self.class_indices}")

    def __len__(self) -> int:
        return len(self.confidences)

    @property
    def class_names(self) -> tuple[str, ...]:
        """
        Name of the class of each region.

        Returns
        -------
        tuple[str, ...]
            One label of the class set per region.
        """
        labels: tuple[str, ...] = self.class_set.labels()
        indices: list[int] = self.class_indices.tolist()
        return tuple(labels[index] for index in indices)

    @property
    def category_ids(self) -> Int64Array:
        """
        Number of the class of each region in the files of the dataset, e.g. for a COCO result file.

        Returns
        -------
        Int64Array
            Category ids, shape (N,).
        """
        return self.class_set.category_ids()[self.class_indices]

    def rows_of_classes(self, class_names: Iterable[str]) -> Int64Array:
        """
        Find the regions of some classes.

        Parameters
        ----------
        class_names : Iterable[str]
            Names or aliases of the classes.

        Returns
        -------
        Int64Array
            Rows in ascending order.

        Raises
        ------
        KeyError
            If a name matches no class.
        """
        return np.flatnonzero(np.isin(self.class_indices, self.class_set.indices_of(class_names))).astype(np.int64)
