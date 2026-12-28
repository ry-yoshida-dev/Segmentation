import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from array_type import BoolArray
from conftest import FAMILIES, SettingsFactory, load_id2label, random_images, settings_of
from image_tools import ImageSize
from model_downloader import WeightsSettings
from PIL import Image
from tiny_checkpoints import INPUT_SIZE, Family, build_processor, save_checkpoint
from transformers import BatchFeature, BeitImageProcessor, Mask2FormerImageProcessor, RfDetrImageProcessor
from transformers.image_utils import SizeDict

from segmentation import (
    DatasetClassSet,
    PanopticResult,
    PanopticSegmenter,
    SegmentationBackend,
    SegmentationExporter,
    SegmentationModel,
    SegmentationModelLoader,
    SegmentationModelSettings,
    SegmentationTask,
    SemanticResult,
    SemanticSegmenter,
)
from segmentation.backends.mask_classification import MaskClassificationFamily
from segmentation.backends.mask_classification.model import MaskClassificationModel
from segmentation.backends.pixel_classification import PixelClassificationFamily
from segmentation.backends.pixel_classification.model import PixelClassificationModel
from segmentation.results.raw import MaskPlacement, PixelPrediction, QueryPrediction


def test_a_checkpoint_of_another_family_is_refused(settings_factory: SettingsFactory) -> None:
    settings: SegmentationModelSettings = settings_factory(MaskClassificationFamily.EOMT)
    with pytest.raises(ValueError, match="model_type 'eomt', not that of the family mask2former"):
        SegmentationModelLoader.load(dataclasses.replace(settings, parameters={"family": "mask2former"}))


def test_a_checkpoint_of_other_classes_is_refused(settings_factory: SettingsFactory) -> None:
    settings: SegmentationModelSettings = settings_factory(PixelClassificationFamily.UPERNET)
    with pytest.raises(ValueError, match="do not match the classes of ade20k"):
        SegmentationModelLoader.load(dataclasses.replace(settings, dataset_class_set=DatasetClassSet.ADE20K))


@pytest.mark.parametrize("family", [MaskClassificationFamily.RF_DETR, PixelClassificationFamily.SEGFORMER])
def test_a_task_the_family_has_no_models_for_is_refused(
    settings_factory: SettingsFactory, family: MaskClassificationFamily | PixelClassificationFamily
) -> None:
    with pytest.raises(ValueError, match=f"{family.value} models are for .* got task panoptic"):
        SegmentationModelLoader.load(dataclasses.replace(settings_factory(family), task=SegmentationTask.PANOPTIC))


@pytest.mark.parametrize("parameters", [{}, {"family": "yolo"}, {"family": "segformer", "stuff_class_names": ["sky"]}])
def test_invalid_parameters_are_refused(
    settings_factory: SettingsFactory, parameters: dict[str, object | None]
) -> None:
    settings: SegmentationModelSettings = settings_factory(PixelClassificationFamily.SEGFORMER)
    with pytest.raises(ValueError, match="family|stuff_class_names|yolo"):
        SegmentationModelLoader.load(dataclasses.replace(settings, parameters=parameters))


def test_a_model_of_its_own_classes_names_its_stuff(tmp_path: Path) -> None:
    family: MaskClassificationFamily = MaskClassificationFamily.EOMT
    save_checkpoint(family, {0: "bolt", 1: "steel", 2: "sky"}, tmp_path / "own")
    settings: SegmentationModelSettings = dataclasses.replace(
        settings_of(family, tmp_path / "own"),
        backend=SegmentationBackend.MASK_CLASSIFICATION,
        parameters={"family": family.value, "stuff_class_names": ["steel", "sky"]},
        weights=WeightsSettings(name=str(tmp_path / "own")),
        dataset_class_set=None,
    )
    result: PanopticResult = PanopticSegmenter(SegmentationModelLoader.load(settings)).segment(random_images()[0])
    assert result.class_set.labels() == ("bolt", "steel", "sky")
    assert len(result) > 0
    assert [name == "bolt" for name in result.class_names] == result.is_thing.tolist()


@pytest.mark.parametrize("family", [PixelClassificationFamily.SEGFORMER, MaskClassificationFamily.EOMT])
def test_a_column_of_background_takes_its_pixels(tmp_path: Path, family: Family) -> None:
    save_checkpoint(family, {0: "background", 1: "crack"}, tmp_path / "own")
    model: SegmentationModel = SegmentationModelLoader.load(
        dataclasses.replace(settings_of(family, tmp_path / "own"), dataset_class_set=None)
    )
    images: list[Image.Image] = random_images()
    assert isinstance(model, (MaskClassificationModel, PixelClassificationModel))
    (prediction,) = model.predict(images[:1], [ImageSize.from_image(images[0])])
    pixels: PixelPrediction = prediction.to_pixels() if isinstance(prediction, QueryPrediction) else prediction
    assert pixels.class_maps.shape[0] == 2
    crack, background = MaskPlacement.resize(pixels.class_maps, pixels.image_size)
    result: SemanticResult = SemanticSegmenter(model).segment(images[0])
    is_crack: BoolArray = (crack >= background).numpy()
    np.testing.assert_array_equal(result.class_map, np.where(is_crack, 0, SemanticResult.NO_CLASS))
    if family is PixelClassificationFamily.SEGFORMER:
        assert 0.0 < is_crack.mean() < 1.0


@pytest.mark.parametrize("family", FAMILIES)
def test_predictions_are_the_outputs_of_transformers(tmp_path: Path, family: Family) -> None:
    directory: Path = save_checkpoint(family, {0: "background", 1: "crack", 2: "stain"}, tmp_path / "own")
    classes_then_background: list[int] = [1, 2, 0]
    image: Image.Image = random_images()[0].resize((100, 50))
    inputs: BatchFeature = build_processor(family, is_split=False)(images=[image], return_tensors="pt")
    with torch.inference_mode():
        outputs: Mapping[str, torch.Tensor] = cast(
            Mapping[str, torch.Tensor],
            family.model_class.from_pretrained(directory).eval()(pixel_values=inputs["pixel_values"]),
        )
    model: SegmentationModel = SegmentationModelLoader.load(
        dataclasses.replace(settings_of(family, directory), dataset_class_set=None)
    )
    (prediction,) = model.predict([image], [ImageSize.from_image(image)])
    if isinstance(family, PixelClassificationFamily):
        assert isinstance(prediction, PixelPrediction)
        torch.testing.assert_close(prediction.class_maps, outputs["logits"][0, classes_then_background])
        return
    assert isinstance(prediction, QueryPrediction)
    is_rf_detr: bool = family is MaskClassificationFamily.RF_DETR
    logits: torch.Tensor = outputs[family.class_output][0]
    scores: torch.Tensor = logits.sigmoid() if is_rf_detr else logits.softmax(dim=1)
    torch.testing.assert_close(prediction.class_scores, scores[:, classes_then_background])
    torch.testing.assert_close(prediction.no_object_scores, torch.zeros(len(scores)) if is_rf_detr else scores[:, -1])
    torch.testing.assert_close(prediction.mask_logits, outputs[family.mask_output][0])
    assert prediction.is_mask_scored != is_rf_detr
    is_padded: bool = family in (MaskClassificationFamily.EOMT, MaskClassificationFamily.EOMT_DINOV3)
    assert prediction.placement == MaskPlacement(
        image_size=ImageSize(width=100, height=50),
        input_size=None if is_rf_detr else ImageSize(width=INPUT_SIZE, height=INPUT_SIZE),
        content_size=ImageSize(width=INPUT_SIZE, height=INPUT_SIZE // 2) if is_padded else None,
    )


def test_a_processor_that_crops_images_is_refused(tmp_path: Path) -> None:
    family: PixelClassificationFamily = PixelClassificationFamily.UPERNET
    directory: Path = save_checkpoint(family, load_id2label("cityscapes"), tmp_path / "crop")
    size: dict[str, int] = {"height": INPUT_SIZE, "width": INPUT_SIZE}
    BeitImageProcessor(size={"shortest_edge": INPUT_SIZE}, crop_size=size, do_center_crop=True).save_pretrained(
        directory
    )
    settings: SegmentationModelSettings = settings_of(family, directory)
    with pytest.raises(ValueError, match="BeitImageProcessor of the checkpoint cuts off edges"):
        SegmentationModelLoader.load(settings)
    with pytest.raises(ValueError, match="cuts off edges"):
        SegmentationExporter().export(settings, tmp_path / "export")
    BeitImageProcessor(size=size, do_center_crop=False).save_pretrained(directory)
    assert SemanticSegmenter(SegmentationModelLoader.load(settings)).segment(random_images()[0]).image_size.width == 80


def test_masks_of_padded_inputs_lie_in_the_image(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(
        MaskClassificationFamily.RF_DETR, load_id2label("coco80_category_ids"), tmp_path / "padded"
    )
    RfDetrImageProcessor(
        size={"shortest_edge": INPUT_SIZE, "longest_edge": INPUT_SIZE},
        pad_size={"height": INPUT_SIZE, "width": INPUT_SIZE},
    ).save_pretrained(directory)
    model: SegmentationModel = SegmentationModelLoader.load(settings_of(MaskClassificationFamily.RF_DETR, directory))
    image: Image.Image = Image.new("RGB", (2 * INPUT_SIZE, INPUT_SIZE))
    (prediction,) = model.predict([image], [ImageSize.from_image(image)])
    assert isinstance(prediction, QueryPrediction)
    # The image fills the upper half of the input, so a mask of the lower half of the input is outside it.
    logits: torch.Tensor = torch.full((1, 16, 16), -5.0)
    logits[:, 8:] = 5.0
    assert float((prediction.placement.to_image(logits) > 0.0).float().mean()) < 0.05


def test_an_image_whose_shorter_side_vanishes_is_named(settings_factory: SettingsFactory) -> None:
    model: SegmentationModel = SegmentationModelLoader.load(settings_factory(MaskClassificationFamily.EOMT))
    with pytest.raises(ValueError, match="1000x2 is too elongated"):
        PanopticSegmenter(model).segment(Image.new("RGB", (1000, 2)))
    tensors: list[torch.Tensor] = [torch.zeros((3, *size), dtype=torch.uint8) for size in ((8, 8), (2, 1000))]
    with pytest.raises(ValueError, match="1000x2 is too elongated"):
        PanopticSegmenter(model).iter_segment_tensors(tensors)


def test_class_maps_of_padded_inputs_cover_the_image_only(tmp_path: Path) -> None:
    family: PixelClassificationFamily = PixelClassificationFamily.UPERNET
    directory: Path = save_checkpoint(family, load_id2label("cityscapes"), tmp_path / "padded")
    Mask2FormerImageProcessor(
        size={"shortest_edge": INPUT_SIZE, "longest_edge": INPUT_SIZE},
        size_divisor=0,
        pad_size=SizeDict(height=INPUT_SIZE, width=INPUT_SIZE),
    ).save_pretrained(directory)
    model: SegmentationModel = SegmentationModelLoader.load(settings_of(family, directory))
    image: Image.Image = Image.new("RGB", (2 * INPUT_SIZE, INPUT_SIZE))
    (prediction,) = model.predict([image], [ImageSize.from_image(image)])
    assert isinstance(prediction, PixelPrediction)
    assert prediction.class_maps.shape[1:] == (INPUT_SIZE // 2, INPUT_SIZE)
