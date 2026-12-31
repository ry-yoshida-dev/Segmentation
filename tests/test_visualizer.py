from collections.abc import Callable

import numpy as np
import pytest
from array_type import BoolArray, Float64Array, Int32Array, UInt8Array
from image_drawing import ChannelOrder, DrawingBackend, ReferenceLength, ScaledLength
from PIL import Image
from segmentation_format import CityscapesClass

from segmentation import InstanceResult, PanopticResult, SemanticResult
from segmentation.visualization import (
    ColorMode,
    LabelFormat,
    SegmentationStyle,
    SegmentationVisualizer,
)
from segmentation.visualization.regions import DrawnRegions

type Result = SemanticResult | InstanceResult | PanopticResult

GRAY: Image.Image = Image.new("RGB", (80, 60), (128, 128, 128))
UNLABELED: LabelFormat = LabelFormat(is_class_name_shown=False, is_confidence_shown=False)
PLAIN: SegmentationStyle = SegmentationStyle(mask_opacity=1.0, outline_width=ScaledLength(0.0), label_format=UNLABELED)


def region_map() -> Int32Array:
    """
    Make the left half region 0, the right one region 1, except for free rows at the bottom.
    """
    regions: Int32Array = np.full((60, 80), -1, dtype=np.int32)
    regions[:50, :40] = 0
    regions[:50, 40:] = 1
    return regions


def results() -> list[Result]:
    regions: Int32Array = region_map()
    cars: list[CityscapesClass] = [CityscapesClass.CAR, CityscapesClass.CAR]
    return [
        SemanticResult(class_map=regions, scores=np.ones((60, 80), dtype=np.float32), class_set=CityscapesClass),
        InstanceResult(
            masks=np.stack([regions == 0, regions == 1]),
            confidences=np.array([0.9, 0.8]),
            class_indices=np.array(cars, dtype=np.int64),
            class_set=CityscapesClass,
        ),
        PanopticResult(
            segment_map=regions,
            confidences=np.array([0.9, 0.8]),
            class_indices=np.array(cars, dtype=np.int64),
            class_set=CityscapesClass,
        ),
    ]


@pytest.mark.parametrize("result", results(), ids=["semantic", "instance", "panoptic"])
@pytest.mark.parametrize("backend", list(DrawingBackend))
def test_regions_of_every_task_are_tinted(result: Result, backend: DrawingBackend) -> None:
    drawn: UInt8Array = np.asarray(SegmentationVisualizer(PLAIN, backend.create_drawer()).draw(GRAY, result))
    assert (drawn[50:] == 128).all()
    assert len(np.unique(drawn[:50, :40].reshape(-1, 3), axis=0)) == 1
    is_one_color: bool = bool((drawn[0, 0] == drawn[0, 79]).all())
    assert is_one_color == (not isinstance(result, SemanticResult))


def test_regions_of_one_class_may_differ_in_color() -> None:
    style: SegmentationStyle = SegmentationStyle(
        mask_opacity=1.0, outline_width=ScaledLength(0.0), label_format=UNLABELED, color_mode=ColorMode.BY_REGION
    )
    drawn: UInt8Array = np.asarray(SegmentationVisualizer(style).draw(GRAY, results()[2]))
    assert (drawn[0, 0] != drawn[0, 79]).any()


def test_a_small_instance_stays_visible_on_a_large_one() -> None:
    masks: BoolArray = np.zeros((2, 60, 80), dtype=np.bool_)
    masks[0, 20:30, 20:30] = True
    masks[1] = True
    result: InstanceResult = InstanceResult(
        masks=masks,
        confidences=np.array([0.9, 0.8]),
        class_indices=np.array([CityscapesClass.PERSON, CityscapesClass.CAR], dtype=np.int64),
        class_set=CityscapesClass,
    )
    drawn: UInt8Array = np.asarray(SegmentationVisualizer(PLAIN).draw(GRAY, result))
    assert (drawn[25, 25] != drawn[50, 50]).any()


def test_a_label_is_anchored_at_the_pixel_of_its_region_nearest_to_the_center() -> None:
    masks: BoolArray = np.zeros((2, 5, 9), dtype=np.bool_)
    masks[0] = True
    masks[1, 0] = masks[1, :, 0] = True
    result: InstanceResult = InstanceResult(
        masks=masks,
        confidences=np.array([0.9, 0.8]),
        class_indices=np.zeros(2, dtype=np.int64),
        class_set=CityscapesClass,
    )
    # The centroid of the second region, an angle, lies outside it, at (2.77, 0.77).
    anchors: Float64Array = DrawnRegions.from_result(result).label_anchors(np.arange(2, dtype=np.int64))
    np.testing.assert_array_equal(anchors, [[4.0, 2.0], [3.0, 0.0]])


def test_labels_are_drawn_on_regions_large_enough() -> None:
    plain: UInt8Array = np.asarray(SegmentationVisualizer(PLAIN).draw(GRAY, results()[1]))
    labeled: SegmentationStyle = SegmentationStyle(mask_opacity=1.0, outline_width=ScaledLength(0.0))
    assert (np.asarray(SegmentationVisualizer(labeled).draw(GRAY, results()[1])) != plain).any()
    small: SegmentationStyle = SegmentationStyle(
        mask_opacity=1.0, outline_width=ScaledLength(0.0), minimum_labeled_fraction=0.9
    )
    np.testing.assert_array_equal(np.asarray(SegmentationVisualizer(small).draw(GRAY, results()[1])), plain)


def test_a_result_without_regions_leaves_the_image() -> None:
    empty: InstanceResult = InstanceResult(
        masks=np.zeros((0, 60, 80), dtype=np.bool_),
        confidences=np.zeros(0),
        class_indices=np.zeros(0, dtype=np.int64),
        class_set=CityscapesClass,
    )
    np.testing.assert_array_equal(np.asarray(SegmentationVisualizer().draw(GRAY, empty)), np.asarray(GRAY))


def test_arrays_are_drawn_in_their_channel_order() -> None:
    pixels: UInt8Array = np.array(GRAY)
    visualizer: SegmentationVisualizer = SegmentationVisualizer(PLAIN)
    rgb: UInt8Array = visualizer.draw(pixels, results()[1], channel_order=ChannelOrder.RGB)
    bgr: UInt8Array = visualizer.draw(pixels, results()[1], channel_order=ChannelOrder.BGR)
    np.testing.assert_array_equal(rgb, bgr[..., ::-1])


def test_a_result_of_another_size_is_refused() -> None:
    with pytest.raises(ValueError, match="canvas size"):
        SegmentationVisualizer().draw(Image.new("RGB", (10, 10)), results()[0])


def test_sizes_relative_to_boxes_are_refused() -> None:
    with pytest.raises(ValueError, match="no boxes"):
        SegmentationStyle(font_size=ScaledLength(ratio=0.1, reference=ReferenceLength.BOX_DIAGONAL))


def test_labels_show_what_is_known() -> None:
    names: list[str] = ["car", "sky"]
    assert LabelFormat().texts(names, np.array([0.9, 0.456])) == ["car 90%", "sky 46%"]
    assert LabelFormat(confidence_decimals=1).texts(names, None) == names
    assert UNLABELED.texts(names, np.array([0.9, 0.5])) == ["", ""]


@pytest.mark.parametrize(
    "build_style",
    [
        lambda: SegmentationStyle(mask_opacity=1.5),
        lambda: SegmentationStyle(plate_opacity=-0.1),
        lambda: SegmentationStyle(minimum_labeled_fraction=1.5),
    ],
)
def test_fractions_outside_their_range_are_refused(build_style: Callable[[], SegmentationStyle]) -> None:
    with pytest.raises(ValueError, match="must be in"):
        build_style()
