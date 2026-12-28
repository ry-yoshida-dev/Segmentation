import numpy as np
import pytest
from conftest import load_id2label
from object_detection_format import Coco80Class
from segmentation_format import Ade20kClass, CityscapesClass, CocoPanopticClass

from segmentation import (
    ClassSet,
    CustomClass,
    CustomClasses,
    DatasetClassSet,
)
from segmentation.classes.thing_finder import ThingClassFinder


@pytest.mark.parametrize(
    ("dataset", "class_count", "thing_count"),
    [
        (DatasetClassSet.COCO80, 80, 80),
        (DatasetClassSet.COCO_PANOPTIC, 133, 80),
        (DatasetClassSet.ADE20K, 150, 100),
        (DatasetClassSet.CITYSCAPES, 19, 8),
    ],
)
def test_classes_are_numbered_as_real_checkpoints_name_them(
    dataset: DatasetClassSet, class_count: int, thing_count: int
) -> None:
    class_set: ClassSet = dataset.class_type
    assert [class_set.find(label) for label in load_id2label(dataset.value).values()] == list(range(class_count))
    assert int(ThingClassFinder.mask_of(class_set).sum()) == thing_count
    assert len(set(class_set.category_ids().tolist())) == class_count


def test_category_ids_are_those_of_the_annotation_files() -> None:
    assert (CocoPanopticClass.PERSON.category_id, CocoPanopticClass.RUG_MERGED.category_id) == (1, 200)
    assert (CityscapesClass.ROAD.category_id, CityscapesClass.BICYCLE.category_id) == (7, 33)
    np.testing.assert_array_equal(CocoPanopticClass.category_ids()[:80], Coco80Class.category_ids())
    assert not CocoPanopticClass.RUG_MERGED.is_thing
    assert Ade20kClass.find("person") is Ade20kClass.PERSON


def test_custom_classes_say_which_are_things() -> None:
    classes: CustomClasses = CustomClasses(
        (CustomClass(3, "Rust", is_thing=True, aliases=("corrosion",)), CustomClass(7, "Steel", is_thing=False))
    )
    assert ThingClassFinder.mask_of(classes).tolist() == [True, False]
    assert classes.category_ids().tolist() == [3, 7]
    assert classes.indices_of([" CORROSION", "steel"]).tolist() == [0, 1]
    with pytest.raises(KeyError, match="wood"):
        classes.indices_of(["wood"])


@pytest.mark.parametrize(
    ("members", "message"),
    [
        ((), "at least one"),
        ((CustomClass(1, "a"), CustomClass(1, "b")), "category ids"),
        ((CustomClass(1, "a"), CustomClass(2, " A ")), "unique after normalization"),
    ],
)
def test_ambiguous_custom_classes_are_refused(members: tuple[CustomClass, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CustomClasses(members)
