from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, cast

import numpy as np
from array_type import Int64Array

from ...classes import ClassSet, CustomClass, CustomClasses, DatasetClassSet


@dataclass(frozen=True, eq=False)
class LabelColumns:
    """
    Which class each output column of a checkpoint's classifier scores.

    Checkpoints number their outputs differently: RF-DETR has 91 columns for the 80 classes of COCO, with ``"N/A"`` at
    the unused ones. Columns are matched to classes by the names in the ``id2label`` of the checkpoint, so a checkpoint
    whose classes are not those of the dataset is rejected.

    Attributes
    ----------
    class_set : ClassSet
        Classes of the results.
    column_of_class : Int64Array
        Column of each class, in class set order, shape (C,).
    column_count : int
        Number of columns ``id2label`` names.

    Raises
    ------
    ValueError
        If not every class has a column of its own.
    """

    PLACEHOLDER_LABELS: ClassVar[frozenset[str]] = frozenset({"n/a", "none", "background", "__background__", ""})
    MISMATCH_REPORT_LIMIT: ClassVar[int] = 5

    class_set: ClassSet
    column_of_class: Int64Array
    column_count: int

    def __post_init__(self) -> None:
        columns: list[int] = self.column_of_class.tolist()
        if len(columns) != len(self.class_set) or len(set(columns)) != len(columns):
            raise ValueError(f"every class of {self.class_set} needs a column of its own.")
        if min(columns) < 0 or max(columns) >= self.column_count:
            raise ValueError(f"columns must be in [0, {self.column_count}).")

    @classmethod
    def from_configuration(
        cls, configuration: Mapping[str, object], dataset: DatasetClassSet | None, stuff_class_names: Collection[str]
    ) -> "LabelColumns":
        """
        Find the column of every class from the ``id2label`` of a checkpoint.

        Parameters
        ----------
        configuration : Mapping[str, object]
            The ``config.json`` of the checkpoint.
        dataset : DatasetClassSet | None
            Dataset the checkpoint was trained on; None takes the labels as the checkpoint's own classes.
        stuff_class_names : Collection[str]
            Which of the checkpoint's own classes are stuff; must be empty with a dataset, which says so itself.

        Returns
        -------
        LabelColumns
            Column of every class.

        Raises
        ------
        ValueError
            If there is no ``id2label`` with the keys ``0`` to ``K - 1``, its labels do not match the classes of the
            dataset, or ``stuff_class_names`` names no label.
        """
        labels: list[str] = cls._labels(configuration)
        if dataset is None:
            return cls.for_custom_classes(labels, stuff_class_names)
        if stuff_class_names:
            raise ValueError(f"stuff_class_names is for models of their own classes; {dataset} defines its stuff.")
        return cls.for_dataset(labels, dataset)

    @classmethod
    def for_dataset(cls, labels: list[str], dataset: DatasetClassSet) -> "LabelColumns":
        """
        Match the columns of a checkpoint trained on a public dataset to the classes of the dataset.

        Parameters
        ----------
        labels : list[str]
            Label of every column.
        dataset : DatasetClassSet
            Dataset the checkpoint was trained on.

        Returns
        -------
        LabelColumns
            Column of every class.

        Raises
        ------
        ValueError
            If a label that is no placeholder names no class, two name the same, or a class has no column.
        """
        class_set: ClassSet = dataset.class_type
        class_of_column: dict[int, int | None] = {
            column: class_set.find(label) for column, label in enumerate(labels) if not cls.is_placeholder_label(label)
        }
        counts: Counter[int | None] = Counter(class_of_column.values())
        names: tuple[str, ...] = class_set.labels()
        mismatches: list[str] = [
            *(f"{labels[column]!r} is no class" for column, index in class_of_column.items() if index is None),
            *(f"{name!r} has {counts[index]} columns" for index, name in enumerate(names) if counts[index] != 1),
        ]
        if mismatches:
            raise ValueError(
                f"the {len(labels)} checkpoint labels do not match the classes of {dataset}, with {len(mismatches)} "
                + f"mismatches: {'; '.join(mismatches[: cls.MISMATCH_REPORT_LIMIT])}. "
                + "Leave dataset_class_set unset for a checkpoint trained on its own classes."
            )
        column_of_class: dict[int, int] = {
            index: column for column, index in class_of_column.items() if index is not None
        }
        return cls(
            class_set=class_set,
            column_of_class=np.array([column_of_class[index] for index in range(len(names))], dtype=np.int64),
            column_count=len(labels),
        )

    @classmethod
    def for_custom_classes(cls, labels: list[str], stuff_class_names: Collection[str]) -> "LabelColumns":
        """
        Take the labels of a checkpoint trained on its own dataset as the classes.

        Every column that is not a placeholder becomes a class, in column order, with the column as category id.

        Parameters
        ----------
        labels : list[str]
            Label of every column.
        stuff_class_names : Collection[str]
            Labels of the classes that are stuff.

        Returns
        -------
        LabelColumns
            Columns of the ``CustomClasses``.

        Raises
        ------
        ValueError
            If every label is a placeholder, two labels share a name, or a stuff name is no label or a placeholder.
        """
        columns: list[int] = [column for column, label in enumerate(labels) if not cls.is_placeholder_label(label)]
        unknown: list[str] = sorted(set(stuff_class_names) - {labels[column] for column in columns})
        if unknown:
            raise ValueError(
                f"stuff_class_names {unknown} are not among the labels of the checkpoint, or mark columns of no class."
            )
        class_set: CustomClasses = CustomClasses(
            tuple(
                CustomClass(category_id=column, label=labels[column], is_thing=labels[column] not in stuff_class_names)
                for column in columns
            )
        )
        return cls(class_set=class_set, column_of_class=np.array(columns, dtype=np.int64), column_count=len(labels))

    @classmethod
    def is_placeholder_label(cls, label: str) -> bool:
        """
        Whether a checkpoint label marks a column of no class, such as ``"N/A"``.

        Parameters
        ----------
        label : str
            Label of a column.

        Returns
        -------
        bool
            True for placeholder labels, ignoring case and surrounding whitespace.
        """
        return label.strip().casefold() in cls.PLACEHOLDER_LABELS

    @cached_property
    def background_columns(self) -> Int64Array:
        """
        Columns ``id2label`` names that score no class, by a placeholder label such as ``"background"``.

        Returns
        -------
        Int64Array
            Columns in ascending order, shape (B,).
        """
        return np.setdiff1d(np.arange(self.column_count, dtype=np.int64), self.column_of_class)

    @cached_property
    def decoded_order(self) -> Int64Array:
        """
        Every column in the order the raw predictions hold them: the classes, then the background.

        Returns
        -------
        Int64Array
            Columns, shape (C + B,).
        """
        return np.concatenate([self.column_of_class, self.background_columns])

    @staticmethod
    def _labels(configuration: Mapping[str, object]) -> list[str]:
        id2label: object = configuration.get("id2label")
        if not isinstance(id2label, dict) or not id2label:
            raise ValueError("the configuration of the checkpoint has no id2label.")
        labels: dict[str, object] = {str(key): label for key, label in cast(dict[object, object], id2label).items()}
        ordered: list[object] = [labels.get(str(column)) for column in range(len(labels))]
        names: list[str] = [label for label in ordered if isinstance(label, str)]
        if len(names) != len(labels):
            raise ValueError(f"id2label must map 0 to {len(labels) - 1} to strings. got {labels}")
        return names
