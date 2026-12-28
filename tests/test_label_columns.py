import pytest
from conftest import load_id2label
from object_detection_format import Coco80Class

from segmentation import CustomClasses, DatasetClassSet
from segmentation.backends.checkpoint.label_columns import LabelColumns


def configuration(labels: dict[int, str]) -> dict[str, object]:
    return {"id2label": {str(column): label for column, label in labels.items()}}


def test_columns_numbered_by_category_id_give_the_classes_of_the_dataset() -> None:
    columns: LabelColumns = LabelColumns.from_configuration(
        configuration(load_id2label("coco80_category_ids")), DatasetClassSet.COCO80, ()
    )
    assert columns.class_set is Coco80Class
    assert columns.column_of_class.tolist() == Coco80Class.category_ids().tolist()
    assert columns.column_count == 91
    assert len(columns.background_columns) == 11


@pytest.mark.parametrize("dataset", list(DatasetClassSet))
def test_contiguous_columns_are_the_class_indices(dataset: DatasetClassSet) -> None:
    columns: LabelColumns = LabelColumns.from_configuration(configuration(load_id2label(dataset.value)), dataset, ())
    assert columns.column_of_class.tolist() == list(range(len(columns.class_set)))
    assert columns.background_columns.size == 0


def test_labels_of_another_dataset_are_refused() -> None:
    labels: dict[int, str] = load_id2label("cityscapes")
    with pytest.raises(ValueError, match="do not match the classes of ade20k"):
        LabelColumns.from_configuration(configuration(labels), DatasetClassSet.ADE20K, ())
    labels[0] = labels[1]
    with pytest.raises(ValueError, match="'road' has 0 columns; 'sidewalk' has 2 columns"):
        LabelColumns.from_configuration(configuration(labels), DatasetClassSet.CITYSCAPES, ())


def test_own_classes_come_from_the_labels() -> None:
    columns: LabelColumns = LabelColumns.from_configuration(
        configuration({0: "background", 1: "crack", 2: "wall"}), None, ("wall",)
    )
    class_set: object = columns.class_set
    assert isinstance(class_set, CustomClasses)
    assert [(member.category_id, member.label, member.is_thing) for member in class_set.members] == [
        (1, "crack", True),
        (2, "wall", False),
    ]
    assert columns.column_of_class.tolist() == [1, 2]
    assert columns.background_columns.tolist() == [0]
    assert columns.decoded_order.tolist() == [1, 2, 0]


def test_stuff_names_are_checked() -> None:
    with pytest.raises(ValueError, match="not among the labels"):
        LabelColumns.from_configuration(configuration({0: "crack"}), None, ("sky",))
    with pytest.raises(ValueError, match="mark columns of no class"):
        LabelColumns.from_configuration(configuration({0: "background", 1: "crack"}), None, ("background",))
    with pytest.raises(ValueError, match="defines its stuff"):
        LabelColumns.from_configuration(
            configuration(load_id2label("cityscapes")), DatasetClassSet.CITYSCAPES, ("sky",)
        )


@pytest.mark.parametrize("document", [{}, {"id2label": {}}, {"id2label": {"1": "a"}}, {"id2label": {"0": 5}}])
def test_malformed_labels_are_refused(document: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="id2label"):
        LabelColumns.from_configuration(document, None, ())
