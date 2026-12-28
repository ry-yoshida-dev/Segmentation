import io
import urllib.request

import numpy as np
import pytest
from array_type import BoolArray
from PIL import Image

from segmentation import (
    SEGMENTATION_PRESETS,
    InstanceResult,
    InstanceSegmenter,
    PanopticResult,
    PanopticSegmenter,
    SegmentationModel,
    SegmentationModelLoader,
    SemanticResult,
    SemanticSegmenter,
)

# Two cats on a couch with two remotes, from the COCO 2017 validation set.
IMAGE_URL: str = "http://images.cocodataset.org/val2017/000000039769.jpg"


@pytest.fixture(scope="module")
def cats() -> Image.Image:
    with urllib.request.urlopen(IMAGE_URL, timeout=60) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "name",
    [
        "mask_classification/eomt/coco_panoptic_small_640",
        "mask_classification/eomt_dinov3/coco_panoptic_small_640",
        "mask_classification/mask2former/coco_instance_swin_tiny",
        "mask_classification/rf_detr/coco_instance_nano",
    ],
)
def test_real_models_find_two_cats_side_by_side(cats: Image.Image, name: str) -> None:
    model: SegmentationModel = SegmentationModelLoader.load(SEGMENTATION_PRESETS.load(name))
    result: InstanceResult = InstanceSegmenter(model).segment(cats)
    found: InstanceResult = result.select(result.rows_of_classes(["cat"]))
    assert len(found) == 2
    both: BoolArray = found.masks.all(axis=0)
    assert both.sum() < 0.05 * found.pixel_counts().min()
    assert sorted((found.xyxy[:, 0] > cats.width / 2 - 20).tolist()) == [False, True]


@pytest.mark.pretrained
def test_a_real_panoptic_model_covers_the_image(cats: Image.Image) -> None:
    model: SegmentationModel = SegmentationModelLoader.load(
        SEGMENTATION_PRESETS.load("mask_classification/eomt/coco_panoptic_small_640")
    )
    panoptic: PanopticResult = PanopticSegmenter(model).segment(cats)
    semantic: SemanticResult = SemanticSegmenter(model).segment(cats)
    assert (panoptic.segment_map != PanopticResult.NO_SEGMENT).mean() > 0.9
    assert (panoptic.class_map() == semantic.class_map).mean() > 0.9


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "name",
    ["pixel_classification/segformer/ade20k_semantic_b0", "pixel_classification/upernet/ade20k_semantic_swin_small"],
)
def test_real_semantic_models_score_every_pixel(cats: Image.Image, name: str) -> None:
    result: SemanticResult = SemanticSegmenter(SegmentationModelLoader.load(SEGMENTATION_PRESETS.load(name))).segment(
        cats
    )
    assert (result.class_map != SemanticResult.NO_CLASS).all()
    assert 0.3 < float(np.mean(result.scores)) <= 1.0
