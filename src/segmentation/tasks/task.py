from enum import StrEnum


class SegmentationTask(StrEnum):
    """
    What a model was trained to predict, and what a segmenter is asked for.

    Attributes
    ----------
    SEMANTIC : str
        A class for every pixel; instances of one class are not told apart.
    INSTANCE : str
        A mask for every object; masks may overlap, and pixels of no object are in none.
    PANOPTIC : str
        One segment for every pixel: each object of a thing class, and all pixels of each stuff class together.
    """

    SEMANTIC = "semantic"
    INSTANCE = "instance"
    PANOPTIC = "panoptic"

    @property
    def provided_tasks(self) -> frozenset["SegmentationTask"]:
        """
        Tasks a model trained for this one gives results for.

        Returns
        -------
        frozenset[SegmentationTask]
            Every task for ``PANOPTIC``, whose segments hold the classes of the pixels and the objects; else the task
            itself.
        """
        return frozenset(SegmentationTask) if self is SegmentationTask.PANOPTIC else frozenset({self})
