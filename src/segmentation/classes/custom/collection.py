from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import Int64Array

from .entry import CustomClass


@dataclass(frozen=True, repr=False)
class CustomClasses:
    """
    The classes of a model trained on its own dataset, reported by models whose settings name no public dataset.

    It has the class methods of a ``DatasetClass`` enum, so results carry either as their ``ClassSet``. Names are
    matched ignoring case and surrounding or repeated whitespace, in any script.

    Attributes
    ----------
    members : tuple[CustomClass, ...]
        Classes in index order.

    Raises
    ------
    ValueError
        If there is no class, or category ids or matched names repeat.
    """

    members: tuple[CustomClass, ...]

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("a class set needs at least one class.")
        if len({member.category_id for member in self.members}) != len(self.members):
            raise ValueError("category ids must be unique.")
        counts: Counter[str] = Counter(key for member in self.members for key in self._matching_keys(member))
        repeated: list[str] = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            raise ValueError(f"names and aliases must be unique after normalization. got {repeated}")

    def __len__(self) -> int:
        return len(self.members)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({len(self.members)} classes)"

    def labels(self) -> tuple[str, ...]:
        """
        Name of every class, in index order.

        Returns
        -------
        tuple[str, ...]
            ``label`` of every member, as the training data spells it.
        """
        return tuple(member.label for member in self.members)

    def category_ids(self) -> Int64Array:
        """
        Give the number every class has in the training data, in index order.

        Returns
        -------
        Int64Array
            ``category_id`` of every member, shape (C,).
        """
        return np.array([member.category_id for member in self.members], dtype=np.int64)

    def find(self, name: str) -> int | None:
        """
        Find the class a name or alias spells.

        Parameters
        ----------
        name : str
            Class name.

        Returns
        -------
        int | None
            Class index, or None when no class matches.
        """
        return self._indices_by_key.get(self._matching_key(name))

    def indices_of(self, names: Iterable[str]) -> Int64Array:
        """
        Find the class indices of several names.

        Parameters
        ----------
        names : Iterable[str]
            Class names or aliases.

        Returns
        -------
        Int64Array
            Index of each name, in the given order, shape (N,).

        Raises
        ------
        KeyError
            If a name matches no class.
        """
        name_list: list[str] = list(names)
        matches: list[int | None] = [self.find(name) for name in name_list]
        unknown: list[str] = [name for name, match in zip(name_list, matches, strict=True) if match is None]
        if unknown:
            raise KeyError(f"{self} has no classes named {unknown}.")
        return np.array(matches, dtype=np.int64)

    @cached_property
    def _indices_by_key(self) -> dict[str, int]:
        return {key: index for index, member in enumerate(self.members) for key in self._matching_keys(member)}

    @classmethod
    def _matching_keys(cls, member: CustomClass) -> list[str]:
        return [cls._matching_key(name) for name in (member.label, *member.aliases)]

    @staticmethod
    def _matching_key(name: str) -> str:
        return " ".join(name.split()).casefold()
