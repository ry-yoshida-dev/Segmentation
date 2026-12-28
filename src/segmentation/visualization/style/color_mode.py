from enum import Enum


class ColorMode(Enum):
    """
    What decides the color of each drawn region.

    Attributes
    ----------
    BY_CLASS : str
        The class index, so a class keeps its color across images and checkpoints of one class set.
    BY_REGION : str
        The region's position in the result, so objects of one class differ in color. Semantic results have one region
        per class, in class order.
    SINGLE : str
        One color for every region.
    """

    BY_CLASS = "by_class"
    BY_REGION = "by_region"
    SINGLE = "single"
