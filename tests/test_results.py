import numpy as np
import pytest
import torch
from array_type import BoolArray, Int32Array
from segmentation_format import CityscapesClass

from segmentation import (
    InstanceResult,
    InstanceTensors,
    PanopticResult,
    PanopticTensors,
    SemanticResult,
    SemanticTensors,
)


def masks(*boxes: tuple[int, int, int, int]) -> BoolArray:
    """
    Rectangles (left, top, right, bottom) in an image of 10 by 6 pixels.
    """
    stacked: BoolArray = np.zeros((len(boxes), 6, 10), dtype=np.bool_)
    for index, (left, top, right, bottom) in enumerate(boxes):
        stacked[index, top:bottom, left:right] = True
    return stacked


def instances() -> InstanceResult:
    return InstanceResult(
        masks=masks((0, 0, 10, 6), (2, 1, 5, 4)),
        confidences=np.array([0.9, 0.6]),
        class_indices=np.array([CityscapesClass.CAR, CityscapesClass.PERSON], dtype=np.int64),
        class_set=CityscapesClass,
    )


def test_boxes_of_instances_bound_their_masks() -> None:
    result: InstanceResult = instances()
    assert result.xyxy.tolist() == [[0.0, 0.0, 10.0, 6.0], [2.0, 1.0, 5.0, 4.0]]
    assert result.pixel_counts().tolist() == [60, 9]
    assert (result.image_size.width, result.image_size.height) == (10, 6)


def test_instances_are_selected_by_class() -> None:
    result: InstanceResult = instances()
    people: InstanceResult = result.select(result.rows_of_classes(["person"]))
    assert people.class_names == ("person",)
    assert people.category_ids.tolist() == [24]
    assert people.xyxy.tolist() == [[2.0, 1.0, 5.0, 4.0]]


def test_no_instances_is_a_result() -> None:
    result: InstanceResult = instances().select(np.zeros(0, dtype=np.int64))
    assert len(result) == 0
    assert result.xyxy.shape == (0, 4)
    assert result.image_size.width == 10


@pytest.mark.parametrize("row", [-1, 2])
def test_rows_that_do_not_exist_are_refused(row: int) -> None:
    with pytest.raises(IndexError, match="rows must be in"):
        instances().select(np.array([row], dtype=np.int64))


def test_instances_are_selected_by_a_mask() -> None:
    result: InstanceResult = instances()
    confident: InstanceResult = result.select(result.confidences > 0.7)
    assert confident.class_names == ("car",)
    # A mask of one instance is no row: True is not the missing row 1.
    assert len(confident.select(confident.confidences > 0.7)) == 1
    assert len(confident.select(confident.confidences > 0.95)) == 0
    with pytest.raises(IndexError):
        result.select(np.array([True]))


def test_panoptic_segments_give_masks_and_classes() -> None:
    segment_map: Int32Array = np.full((6, 10), PanopticResult.NO_SEGMENT, dtype=np.int32)
    segment_map[:2] = 0
    segment_map[4:, :5] = 1
    result: PanopticResult = PanopticResult(
        segment_map=segment_map,
        confidences=np.array([0.9, 0.8]),
        class_indices=np.array([CityscapesClass.SKY, CityscapesClass.CAR], dtype=np.int64),
        class_set=CityscapesClass,
    )
    assert result.is_thing.tolist() == [False, True]
    assert result.pixel_counts().tolist() == [20, 10]
    np.testing.assert_array_equal(result.masks(), masks((0, 0, 10, 2), (0, 4, 5, 6)))
    class_map: Int32Array = result.class_map()
    assert (class_map[0, 0], class_map[5, 0], class_map[3, 0]) == (
        CityscapesClass.SKY,
        CityscapesClass.CAR,
        SemanticResult.NO_CLASS,
    )


def test_semantic_results_count_and_select_pixels() -> None:
    class_map: Int32Array = np.full((6, 10), SemanticResult.NO_CLASS, dtype=np.int32)
    class_map[:2] = CityscapesClass.SKY
    result: SemanticResult = SemanticResult(
        class_map=class_map, scores=np.ones((6, 10), dtype=np.float32), class_set=CityscapesClass
    )
    assert result.pixel_counts().sum() == 20
    assert int(result.mask_of("sky").sum()) == 20
    assert not result.mask_of("road").any()


def test_inconsistent_results_are_refused() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        InstanceResult(
            masks=masks((0, 0, 0, 0)),
            confidences=np.array([0.5]),
            class_indices=np.array([0], dtype=np.int64),
            class_set=CityscapesClass,
        )
    with pytest.raises(ValueError, match="class_indices"):
        InstanceResult(
            masks=masks((0, 0, 1, 1)),
            confidences=np.array([0.5]),
            class_indices=np.array([19], dtype=np.int64),
            class_set=CityscapesClass,
        )
    with pytest.raises(ValueError, match="segment_map"):
        PanopticResult(
            segment_map=np.zeros((2, 2), dtype=np.int32),
            confidences=np.zeros(0),
            class_indices=np.zeros(0, dtype=np.int64),
            class_set=CityscapesClass,
        )
    with pytest.raises(ValueError, match="class_map"):
        SemanticResult(
            class_map=np.full((2, 2), 19, dtype=np.int32),
            scores=np.zeros((2, 2), dtype=np.float32),
            class_set=CityscapesClass,
        )


def test_half_precision_results_reach_the_host() -> None:
    tensors: PanopticTensors = PanopticTensors(
        segment_map=torch.zeros((2, 2), dtype=torch.int32),
        confidences=torch.tensor([0.5], dtype=torch.bfloat16),
        class_indices=torch.tensor([3]),
        class_set=CityscapesClass,
    )
    assert tensors.to_result().confidences.tolist() == [0.5]


def test_results_share_no_memory_with_their_tensors() -> None:
    zeros: torch.Tensor = torch.zeros((2, 2), dtype=torch.int32)
    classes: torch.Tensor = torch.zeros(1, dtype=torch.int64)
    ones: torch.Tensor = torch.ones(1)
    masks_of_one: torch.Tensor = torch.ones((1, 2, 2), dtype=torch.bool)
    scores: torch.Tensor = torch.ones((2, 2))
    semantic: SemanticResult = SemanticTensors(class_map=zeros, scores=scores, class_set=CityscapesClass).to_result()
    instance: InstanceResult = InstanceTensors(
        masks=masks_of_one, confidences=ones, class_indices=classes, class_set=CityscapesClass
    ).to_result()
    panoptic: PanopticResult = PanopticTensors(
        segment_map=zeros, confidences=ones, class_indices=classes, class_set=CityscapesClass
    ).to_result()
    for tensor in (zeros, classes, ones, masks_of_one, scores):
        tensor.fill_(0 if tensor.any() else 1)
    assert (semantic.class_map == 0).all()
    assert (semantic.scores == 1.0).all()
    assert instance.masks.all()
    assert (instance.confidences[0], instance.class_indices[0]) == (1.0, 0)
    assert (panoptic.segment_map == 0).all()
    assert (panoptic.confidences[0], panoptic.class_indices[0]) == (1.0, 0)
