from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from ...tasks import SegmentationTask

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class CheckpointFamily(Protocol):
    """
    What ``SegmentationCheckpoint`` needs to know of a model family, given by the family enum of each backend.
    """

    @property
    def value(self) -> str:
        """
        Name of the family.

        Returns
        -------
        str
            Value of the enum member, as settings and export manifests write it.
        """
        ...

    @property
    def model_class(self) -> type[PreTrainedModel]:
        """
        The ``transformers`` class that loads the weights of the family.

        Returns
        -------
        type[PreTrainedModel]
            Segmentation model of the family.
        """
        ...

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs of the model that are used.

        Returns
        -------
        tuple[str, ...]
            Names in the output of the ``transformers`` model.
        """
        ...

    @property
    def tasks(self) -> frozenset[SegmentationTask]:
        """
        Tasks checkpoints of the family can be trained for.

        Returns
        -------
        frozenset[SegmentationTask]
            Tasks ``settings.task`` may name.
        """
        ...
