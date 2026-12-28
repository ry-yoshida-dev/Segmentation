import numpy as np
from array_type import BoolArray
from segmentation_format import PanopticClass

from . import ClassSet
from .custom import CustomClasses


class ThingClassFinder:
    """
    Tells things, whose instances are separate segments, from stuff, in any ``ClassSet``.
    """

    @staticmethod
    def mask_of(class_set: ClassSet) -> BoolArray:
        """
        Find the things of a class set.

        Parameters
        ----------
        class_set : ClassSet
            Class set; one of an object detection dataset, such as ``Coco80Class``, holds things only.

        Returns
        -------
        BoolArray
            Whether each class is a thing, in index order, shape (C,).
        """
        if isinstance(class_set, CustomClasses):
            return np.array([member.is_thing for member in class_set.members], dtype=np.bool_)
        return np.array([not isinstance(member, PanopticClass) or member.is_thing for member in class_set], np.bool_)
