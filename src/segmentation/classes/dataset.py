from enum import StrEnum

from object_detection_format import Coco80Class, DatasetClass
from segmentation_format import Ade20kClass, CityscapesClass, CocoPanopticClass


class DatasetClassSet(StrEnum):
    """
    Classes of public segmentation datasets a model can report, chosen by ``dataset_class_set`` of the settings.

    Attributes
    ----------
    COCO80 : str
        The 80 object classes of COCO instance segmentation, whatever the numbering of the checkpoint's outputs.
    COCO_PANOPTIC : str
        The 80 things and 53 stuff classes of COCO panoptic segmentation.
    ADE20K : str
        The 100 things and 50 stuff classes of ADE20K scene parsing.
    CITYSCAPES : str
        The 8 things and 11 stuff classes of Cityscapes.
    """

    COCO80 = "coco80"
    COCO_PANOPTIC = "coco_panoptic"
    ADE20K = "ade20k"
    CITYSCAPES = "cityscapes"

    @property
    def class_type(self) -> type[DatasetClass]:
        """
        Enum of the classes, which results carry as their class set.

        Returns
        -------
        type[DatasetClass]
            Enum numbered from 0 without gaps, whose values are the class indices of results.
        """
        match self:
            case DatasetClassSet.COCO80:
                return Coco80Class
            case DatasetClassSet.COCO_PANOPTIC:
                return CocoPanopticClass
            case DatasetClassSet.ADE20K:
                return Ade20kClass
            case DatasetClassSet.CITYSCAPES:
                return CityscapesClass
