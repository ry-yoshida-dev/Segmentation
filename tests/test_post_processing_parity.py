"""Decoding of random predictions against the post-processing of ``transformers``."""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from array_type import BoolArray, Int32Array
from image_tools import ImageSize
from segmentation_format import CityscapesClass
from tiny_checkpoints import eomt_processor
from transformers import RfDetrImageProcessor

from segmentation import (
    InstancePostProcessing,
    InstanceResult,
    PanopticPostProcessing,
    PanopticResult,
    SemanticPostProcessing,
    SemanticResult,
)
from segmentation.backends.checkpoint import InputRow
from segmentation.backends.mask_classification.window_merger import WindowMerger
from segmentation.classes.thing_finder import ThingClassFinder
from segmentation.postprocessing import InstanceDecoder, PanopticDecoder, SemanticDecoder
from segmentation.results.raw import MaskPlacement, PixelPrediction, QueryPrediction
from segmentation.utils import MapSlicer

CLASS_COUNT: int = len(CityscapesClass)
QUERY_COUNT: int = 30
INPUT: ImageSize = ImageSize(width=64, height=64)
WIDE: ImageSize = ImageSize(width=160, height=90)
WIDE_CONTENT: ImageSize = ImageSize(width=64, height=36)
SQUARE: ImageSize = ImageSize(width=100, height=100)


def random_logits(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Class logits, mostly confident, and smooth mask logits.
    """
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    class_logits: torch.Tensor = torch.randn((QUERY_COUNT, CLASS_COUNT + 1), generator=generator) * 6.0
    coarse: torch.Tensor = torch.randn((1, QUERY_COUNT, 4, 4), generator=generator) * 6.0 - 5.0
    mask_logits: torch.Tensor = torch.nn.functional.interpolate(coarse, size=(16, 16), mode="bicubic")[0]
    return class_logits, mask_logits


def query_prediction(
    class_logits: torch.Tensor, mask_logits: torch.Tensor, image_size: ImageSize, content_size: ImageSize | None
) -> QueryPrediction:
    probabilities: torch.Tensor = class_logits.softmax(dim=1)
    return QueryPrediction(
        class_scores=probabilities[:, :-1],
        no_object_scores=probabilities[:, -1],
        mask_logits=mask_logits,
        is_mask_scored=True,
        placement=MaskPlacement(image_size=image_size, input_size=INPUT, content_size=content_size),
    )


def reference_outputs(
    class_logits: torch.Tensor, mask_logits: torch.Tensor, offsets: list[tuple[int, int, int]] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(class_queries_logits=class_logits, masks_queries_logits=mask_logits, patch_offsets=offsets)


@pytest.fixture(params=[MapSlicer.MAXIMUM_VALUES, 1], ids=["at_once", "one_map_at_a_time"])
def maximum_values(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """
    Every decoding is compared whole and in the smallest slices.
    """
    values: int = cast(int, request.param)
    monkeypatch.setattr(MapSlicer, "MAXIMUM_VALUES", values)
    return values


@pytest.mark.usefixtures("maximum_values")
@pytest.mark.parametrize("seed", range(5))
def test_panoptic_segments_equal_the_reference(seed: int) -> None:
    class_logits, mask_logits = random_logits(seed)
    options: PanopticPostProcessing = PanopticPostProcessing(confidence_threshold=0.5, overlap_threshold=0.1)
    result: PanopticResult = PanopticDecoder.decode(
        query_prediction(class_logits, mask_logits, WIDE, WIDE_CONTENT), CityscapesClass, options
    ).to_result()
    stuff: list[int] = np.flatnonzero(~ThingClassFinder.mask_of(CityscapesClass)).tolist()
    references: list[dict[str, object]] = cast(
        list[dict[str, object]],
        eomt_processor(is_split=False).post_process_panoptic_segmentation(
            reference_outputs(class_logits[None], mask_logits[None]),
            target_sizes=[(WIDE.height, WIDE.width)],
            threshold=options.confidence_threshold,
            mask_threshold=options.mask_threshold,
            overlap_mask_area_threshold=options.overlap_threshold,
            stuff_classes=stuff,
        ),
    )
    segments: list[dict[str, float]] = cast(list[dict[str, float]], references[0]["segments_info"])
    np.testing.assert_array_equal(result.segment_map, cast(torch.Tensor, references[0]["segmentation"]).numpy())
    assert len(result) > 3
    assert result.class_indices.tolist() == [segment["label_id"] for segment in segments]
    np.testing.assert_allclose(result.confidences, [segment["score"] for segment in segments], atol=2e-6)


@pytest.mark.usefixtures("maximum_values")
@pytest.mark.parametrize("seed", range(5))
def test_confident_instances_equal_the_reference(seed: int) -> None:
    # Above one half only the best class of a mask can pass, which is the only one the reference considers.
    class_logits, mask_logits = random_logits(seed)
    class_logits[:, ThingClassFinder.mask_of(CityscapesClass).tolist().index(True) :] += 4.0
    options: InstancePostProcessing = InstancePostProcessing(confidence_threshold=0.5)
    prediction: QueryPrediction = query_prediction(class_logits, mask_logits, WIDE, WIDE_CONTENT)
    result: InstanceResult = InstanceDecoder.decode(prediction, CityscapesClass, options).to_result()
    references: list[dict[str, object]] = cast(
        list[dict[str, object]],
        eomt_processor(is_split=False).post_process_instance_segmentation(
            reference_outputs(class_logits[None], mask_logits[None]),
            target_sizes=[(WIDE.height, WIDE.width)],
            threshold=options.confidence_threshold,
        ),
    )
    segments: list[dict[str, float]] = cast(list[dict[str, float]], references[0]["segments_info"])
    is_thing: BoolArray = ThingClassFinder.mask_of(CityscapesClass)
    things: list[dict[str, float]] = [segment for segment in segments if is_thing[int(segment["label_id"])]]
    expected: list[tuple[float, int]] = sorted(
        ((segment["score"], int(segment["label_id"])) for segment in things), reverse=True
    )
    assert len(expected) > 3
    assert result.class_indices.tolist() == [class_index for _, class_index in expected]
    np.testing.assert_allclose(result.confidences, [score for score, _ in expected], atol=2e-6)
    # The reference paints instances over each other, so a pixel in one of its instances is in one of the masks.
    painted: BoolArray = np.isin(
        cast(torch.Tensor, references[0]["segmentation"]).numpy(), [int(segment["id"]) for segment in things]
    )
    assert (result.masks.any(axis=0) >= painted).all()


@pytest.mark.usefixtures("maximum_values")
@pytest.mark.parametrize("seed", range(3))
def test_instances_scored_by_class_alone_equal_the_reference_of_rf_detr(seed: int) -> None:
    class_logits, mask_logits = random_logits(seed)
    class_logits = class_logits[:, :-1] * 0.3
    is_thing: BoolArray = ThingClassFinder.mask_of(CityscapesClass)
    class_logits[:, torch.from_numpy(~is_thing)] = -100.0
    prediction: QueryPrediction = QueryPrediction(
        class_scores=class_logits.sigmoid(),
        no_object_scores=torch.zeros(QUERY_COUNT),
        mask_logits=mask_logits,
        is_mask_scored=False,
        placement=MaskPlacement(image_size=WIDE),
    )
    result: InstanceResult = InstanceDecoder.decode(
        prediction, CityscapesClass, InstancePostProcessing(max_instances=QUERY_COUNT)
    ).to_result()
    (reference,) = RfDetrImageProcessor().post_process_instance_segmentation(
        SimpleNamespace(logits=class_logits[None], pred_masks=mask_logits[None]),
        target_sizes=[(WIDE.height, WIDE.width)],
        return_binary_maps=True,
    )
    assert len(result) > 3
    assert result.class_indices.tolist() == [segment["label_id"] for segment in reference["segments_info"]]
    np.testing.assert_array_equal(result.masks, reference["segmentation"].numpy().astype(np.bool_))


@pytest.mark.usefixtures("maximum_values")
@pytest.mark.parametrize("seed", range(3))
def test_class_maps_equal_the_reference(seed: int) -> None:
    class_logits, mask_logits = random_logits(seed)
    result: SemanticResult = SemanticDecoder.decode(
        query_prediction(class_logits, mask_logits, SQUARE, None), CityscapesClass, SemanticPostProcessing()
    ).to_result()
    (reference,) = eomt_processor(is_split=False).post_process_semantic_segmentation(
        reference_outputs(class_logits[None], mask_logits[None]), target_sizes=[(SQUARE.height, SQUARE.width)]
    )
    expected: Int32Array = cast(torch.Tensor, reference).numpy().astype(np.int32)
    assert (result.class_map == expected).mean() > 0.999


@pytest.mark.parametrize("image_size", [ImageSize(width=160, height=100), ImageSize(width=100, height=160)])
def test_joined_windows_equal_the_reference(image_size: ImageSize) -> None:
    longer_side: int = 102
    starts: list[int] = [0, 38]
    content: ImageSize = (
        ImageSize(width=longer_side, height=64)
        if image_size.width > image_size.height
        else ImageSize(width=64, height=longer_side)
    )
    logits: list[tuple[torch.Tensor, torch.Tensor]] = [random_logits(seed) for seed in range(2)]
    class_maps: torch.Tensor = WindowMerger.merge(
        [query_prediction(*window, INPUT, None).to_pixels().class_maps for window in logits],
        [InputRow(image_index=0, input_size=INPUT, content_size=content, window_start=start) for start in starts],
    )
    result: SemanticResult = SemanticDecoder.decode(
        PixelPrediction(class_maps=class_maps, is_softmax_scored=False, image_size=image_size),
        CityscapesClass,
        SemanticPostProcessing(),
    ).to_result()
    (reference,) = eomt_processor(is_split=True).post_process_semantic_segmentation(
        reference_outputs(
            torch.stack([classes for classes, _ in logits]),
            torch.stack([masks for _, masks in logits]),
            [(0, start, start + 64) for start in starts],
        ),
        target_sizes=[(image_size.height, image_size.width)],
    )
    assert (result.class_map == reference.numpy()).mean() > 0.999


@pytest.mark.usefixtures("maximum_values")
def test_logits_are_scored_by_their_softmax() -> None:
    logits: torch.Tensor = torch.randn((CLASS_COUNT, 16, 16), generator=torch.Generator().manual_seed(0)) * 3.0
    prediction: PixelPrediction = PixelPrediction(class_maps=logits, is_softmax_scored=True, image_size=SQUARE)
    result: SemanticResult = SemanticDecoder.decode(
        prediction, CityscapesClass, SemanticPostProcessing(score_threshold=0.5)
    ).to_result()
    resized: torch.Tensor = torch.nn.functional.interpolate(logits[None], size=(100, 100), mode="bilinear")[0]
    probabilities, classes = resized.softmax(dim=0).max(dim=0)
    np.testing.assert_allclose(result.scores, probabilities.numpy(), atol=1e-5)
    is_scored: BoolArray = result.class_map != SemanticResult.NO_CLASS
    np.testing.assert_array_equal(is_scored, result.scores >= 0.5)
    np.testing.assert_array_equal(result.class_map[is_scored], classes.numpy()[is_scored])
    assert 0.0 < is_scored.mean() < 1.0
