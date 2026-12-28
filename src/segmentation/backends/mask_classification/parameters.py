from dataclasses import dataclass

from .family import MaskClassificationFamily


@dataclass(frozen=True, kw_only=True)
class MaskClassificationParameters:
    """
    The ``parameters`` section of ``SegmentationModelSettings`` with ``backend: mask_classification``.

    Everything else that differs between checkpoints, such as the input size and the labels of the output columns, is
    read from the checkpoint. ``weights.name`` of the settings is the name or repository id of catalog weights, a local
    checkpoint directory or another Hub repository; with ``runtime`` ``onnx`` or ``triton``, it is a directory
    ``SegmentationExporter`` wrote.

    Attributes
    ----------
    family : MaskClassificationFamily
        Model family the checkpoint must belong to.
    stuff_class_names : tuple[str, ...]
        Labels of the classes that are stuff, such as sky, whose pixels are one segment in panoptic results and which
        have no instances. Only for a model of its own classes, without ``dataset_class_set``. A column labeled
        ``background`` is no class, so it is not named here.
    """

    family: MaskClassificationFamily
    stuff_class_names: tuple[str, ...] = ()
