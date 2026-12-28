from object_detection_format import DatasetClass

from .custom import CustomClass, CustomClasses
from .dataset import DatasetClassSet

type ClassSet = type[DatasetClass] | CustomClasses
"""
The classes the indices of results belong to: the enum of a public dataset, such as ``CocoPanopticClass``, or the
classes of a model trained on other data. Both have ``labels``, ``category_ids``, ``find``, ``indices_of`` and a length;
``ThingClassFinder`` tells the things among them.
"""

__all__ = ["ClassSet", "CustomClass", "CustomClasses", "DatasetClassSet"]
