from dataclasses import dataclass

from .family import PixelClassificationFamily


@dataclass(frozen=True, kw_only=True)
class PixelClassificationParameters:
    """
    The ``parameters`` section of ``SegmentationModelSettings`` with ``backend: pixel_classification``.

    Everything else that differs between checkpoints, such as the input size and the labels of the output columns, is
    read from the checkpoint ``weights.name`` of the settings names, as for ``mask_classification``.

    Attributes
    ----------
    family : PixelClassificationFamily
        Model family the checkpoint must belong to.
    """

    family: PixelClassificationFamily
