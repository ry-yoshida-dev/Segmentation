import numpy as np
import pytest
import torch
from image_tools import ImageSize
from segmentation_format import CityscapesClass

from segmentation import (
    CustomClass,
    CustomClasses,
    InstancePostProcessing,
    InstanceResult,
    PanopticPostProcessing,
    PanopticResult,
    SemanticPostProcessing,
    SemanticResult,
)
from segmentation.postprocessing import InstanceDecoder, PanopticDecoder, SemanticDecoder
from segmentation.results.raw import MaskPlacement, PixelPrediction, QueryPrediction
from segmentation.utils import MapSlicer

SIZE: ImageSize = ImageSize(width=8, height=4)


def prediction(rows: list[tuple[int, float, slice]], *, is_mask_scored: bool = True) -> QueryPrediction:
    """
    One mask per row: its class, class score and columns.
    """
    class_scores: torch.Tensor = torch.zeros((len(rows), len(CityscapesClass)))
    mask_logits: torch.Tensor = torch.full((len(rows), SIZE.height, SIZE.width), -10.0)
    for row, (class_index, score, columns) in enumerate(rows):
        class_scores[row, class_index] = score
        mask_logits[row, :, columns] = 10.0
    return QueryPrediction(
        class_scores=class_scores,
        no_object_scores=torch.zeros(len(rows)),
        mask_logits=mask_logits,
        is_mask_scored=is_mask_scored,
        placement=MaskPlacement(image_size=SIZE),
    )


def test_masks_of_one_stuff_class_are_joined_and_those_of_things_are_not() -> None:
    result: PanopticResult = PanopticDecoder.decode(
        prediction(
            [
                (CityscapesClass.SKY, 0.9, slice(0, 2)),
                (CityscapesClass.CAR, 0.95, slice(2, 4)),
                (CityscapesClass.SKY, 0.99, slice(4, 6)),
                (CityscapesClass.CAR, 0.85, slice(6, 8)),
            ]
        ),
        CityscapesClass,
        PanopticPostProcessing(),
    ).to_result()
    assert result.class_names == ("sky", "car", "car")
    assert result.segment_map[0].tolist() == [0, 0, 1, 1, 0, 0, 2, 2]
    np.testing.assert_allclose(result.confidences, [0.9, 0.95, 0.85], atol=1e-6)


def test_a_mask_that_loses_most_of_its_pixels_is_dropped() -> None:
    result: PanopticResult = PanopticDecoder.decode(
        prediction([(CityscapesClass.CAR, 0.95, slice(0, 6)), (CityscapesClass.BUS, 0.9, slice(1, 7))]),
        CityscapesClass,
        PanopticPostProcessing(),
    ).to_result()
    assert result.class_names == ("car",)
    assert result.segment_map[0].tolist() == [0] * 6 + [PanopticResult.NO_SEGMENT] * 2


def test_masks_of_no_object_give_an_empty_result() -> None:
    masks: QueryPrediction = prediction([(CityscapesClass.CAR, 0.4, slice(0, 4))])
    assert len(PanopticDecoder.decode(masks, CityscapesClass, PanopticPostProcessing()).to_result()) == 0
    assert len(InstanceDecoder.decode(masks, CityscapesClass, InstancePostProcessing()).to_result()) == 0


def test_a_mask_that_is_rather_no_object_is_no_segment() -> None:
    masks: QueryPrediction = prediction(
        [(CityscapesClass.CAR, 0.3, slice(0, 4)), (CityscapesClass.BUS, 0.45, slice(4, 8))]
    )
    masks.no_object_scores[:] = 0.4
    result: PanopticResult = PanopticDecoder.decode(
        masks, CityscapesClass, PanopticPostProcessing(confidence_threshold=0.0)
    ).to_result()
    assert result.class_names == ("bus",)


def test_a_mask_with_no_pixel_above_the_mask_threshold_is_no_segment() -> None:
    masks: QueryPrediction = prediction([(CityscapesClass.CAR, 0.95, slice(0, 0))])
    result: PanopticResult = PanopticDecoder.decode(masks, CityscapesClass, PanopticPostProcessing()).to_result()
    assert len(result) == 0
    assert (result.segment_map == PanopticResult.NO_SEGMENT).all()


def test_a_confidence_equal_to_the_threshold_is_kept() -> None:
    masks: QueryPrediction = prediction([(CityscapesClass.CAR, 0.5, slice(0, 4))], is_mask_scored=False)
    instances: InstanceResult = InstanceDecoder.decode(
        masks, CityscapesClass, InstancePostProcessing(confidence_threshold=0.5)
    ).to_result()
    assert instances.class_names == ("car",)
    segments: PanopticResult = PanopticDecoder.decode(
        masks, CityscapesClass, PanopticPostProcessing(confidence_threshold=0.5)
    ).to_result()
    assert segments.class_names == ("car",)


def test_one_mask_may_be_two_instances_and_stuff_is_none() -> None:
    masks: QueryPrediction = prediction([(CityscapesClass.CAR, 0.6, slice(0, 4)), (CityscapesClass.SKY, 0.9, slice(8))])
    masks.class_scores[0, CityscapesClass.TRUCK] = 0.7
    result: InstanceResult = InstanceDecoder.decode(masks, CityscapesClass, InstancePostProcessing()).to_result()
    assert result.class_names == ("truck", "car")
    np.testing.assert_array_equal(result.masks[0], result.masks[1])
    limited: InstanceResult = InstanceDecoder.decode(
        masks, CityscapesClass, InstancePostProcessing(max_instances=1)
    ).to_result()
    assert limited.class_names == ("truck",)


def test_empty_masks_are_no_instances() -> None:
    masks: QueryPrediction = prediction([(CityscapesClass.CAR, 0.9, slice(0, 0))], is_mask_scored=False)
    assert len(InstanceDecoder.decode(masks, CityscapesClass, InstancePostProcessing()).to_result()) == 0


def test_padding_is_cut_off() -> None:
    placement: MaskPlacement = MaskPlacement(
        image_size=ImageSize(width=8, height=4),
        input_size=ImageSize(width=8, height=8),
        content_size=ImageSize(width=8, height=4),
    )
    maps: torch.Tensor = torch.zeros((1, 8, 8))
    maps[:, 4:] = 100.0
    assert placement.to_image(maps).shape == (1, 4, 8)
    assert float(placement.to_image(maps).max()) == 0.0
    with pytest.raises(ValueError, match="must lie within"):
        MaskPlacement(image_size=SIZE, input_size=SIZE, content_size=ImageSize(width=9, height=4))


def test_slices_cover_every_map_within_the_maximum() -> None:
    size: ImageSize = ImageSize(width=3840, height=2160)
    slices: list[slice] = MapSlicer.slices(150, size)
    covered: list[int] = [index for part in slices for index in range(150)[part]]
    assert covered == list(range(150))
    assert max(len(range(150)[part]) for part in slices) * 3840 * 2160 <= MapSlicer.MAXIMUM_VALUES
    assert len(MapSlicer.slices(2, ImageSize(width=20_000, height=20_000))) == 2


def test_slices_are_bounded_at_the_input_when_it_is_larger_than_the_image() -> None:
    placement: MaskPlacement = MaskPlacement(
        image_size=ImageSize(width=100, height=100), input_size=ImageSize(width=1280, height=1280)
    )
    largest: int = max(len(range(200)[part]) for part in placement.slices(200))
    assert 1 < largest * 1280 * 1280 <= MapSlicer.MAXIMUM_VALUES


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_a_mask_that_loses_nothing_passes_every_overlap_threshold(threshold: float) -> None:
    result: PanopticResult = PanopticDecoder.decode(
        prediction([(CityscapesClass.CAR, 0.95, slice(0, 8))]),
        CityscapesClass,
        PanopticPostProcessing(overlap_threshold=threshold),
    ).to_result()
    assert result.class_names == ("car",)


def test_what_the_background_wins_has_no_class() -> None:
    classes: CustomClasses = CustomClasses((CustomClass(1, "crack"), CustomClass(2, "wall", is_thing=False)))
    mask_logits: torch.Tensor = torch.full((2, 4, 8), -10.0)
    mask_logits[0, :, :4] = 10.0
    mask_logits[1, :, 4:] = 10.0
    masks: QueryPrediction = QueryPrediction(
        class_scores=torch.tensor([[0.9, 0.0, 0.1], [0.4, 0.0, 0.6]]),
        no_object_scores=torch.zeros(2),
        mask_logits=mask_logits,
        is_mask_scored=True,
        placement=MaskPlacement(image_size=SIZE),
    )
    semantic: SemanticResult = SemanticDecoder.decode(masks, classes, SemanticPostProcessing()).to_result()
    assert semantic.class_map[0].tolist() == [0] * 4 + [SemanticResult.NO_CLASS] * 4
    panoptic: PanopticResult = PanopticDecoder.decode(
        masks, classes, PanopticPostProcessing(confidence_threshold=0.0)
    ).to_result()
    assert panoptic.class_names == ("crack",)
    logits: torch.Tensor = torch.zeros((3, 4, 8))
    logits[0, :, :4] = 3.0
    logits[2, :, 4:] = 3.0
    pixels: PixelPrediction = PixelPrediction(class_maps=logits, is_softmax_scored=True, image_size=SIZE)
    semantic = SemanticDecoder.decode(pixels, classes, SemanticPostProcessing()).to_result()
    assert semantic.class_map[0].tolist() == [0] * 4 + [SemanticResult.NO_CLASS] * 4
    np.testing.assert_allclose(semantic.scores[0, 0], float(logits[:, 0, 0].softmax(dim=0)[0]), atol=1e-6)


@pytest.mark.parametrize("is_softmax_scored", [True, False])
def test_pixels_without_a_number_for_a_score_have_no_class(is_softmax_scored: bool) -> None:
    maps: torch.Tensor = torch.full((len(CityscapesClass), 4, 8), torch.nan)
    result: SemanticResult = SemanticDecoder.decode(
        PixelPrediction(class_maps=maps, is_softmax_scored=is_softmax_scored, image_size=SIZE),
        CityscapesClass,
        SemanticPostProcessing(),
    ).to_result()
    assert (result.class_map == SemanticResult.NO_CLASS).all()


def test_malformed_predictions_are_refused() -> None:
    with pytest.raises(ValueError, match="class_maps"):
        PixelPrediction(class_maps=torch.zeros((0, 2, 2)), is_softmax_scored=True, image_size=SIZE)
    with pytest.raises(ValueError, match="must agree"):
        QueryPrediction(
            class_scores=torch.zeros((2, 3)),
            no_object_scores=torch.zeros(3),
            mask_logits=torch.zeros((2, 4, 4)),
            is_mask_scored=True,
            placement=MaskPlacement(image_size=SIZE),
        )
