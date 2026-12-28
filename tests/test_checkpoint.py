import dataclasses
from pathlib import Path

import pytest
from conftest import SettingsFactory, random_images, settings_of
from model_downloader import WeightsSettings
from tiny_checkpoints import save_checkpoint

from segmentation import (
    DatasetClassSet,
    PanopticResult,
    PanopticSegmenter,
    SegmentationBackend,
    SegmentationModelLoader,
    SegmentationModelSettings,
    SegmentationTask,
)
from segmentation.backends.mask_classification import MaskClassificationFamily
from segmentation.backends.pixel_classification import PixelClassificationFamily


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
