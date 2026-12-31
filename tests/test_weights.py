import dataclasses
import re

import pytest
from conftest import SettingsFactory
from license_kit import (
    UNDECLARED_LICENSE,
    DatasetTerms,
    IntendedUse,
    License,
    Permission,
    UseAssessment,
    UsePolicy,
    UseRestrictionError,
)
from model_downloader import HubSnapshot, ModelDownloader, ModelWeights, UnknownModelError, WeightFormat

from segmentation import (
    SEGMENTATION_PRESETS,
    SEGMENTATION_WEIGHTS,
    DatasetClassSet,
    SegmentationModelLoader,
    SegmentationModelSettings,
)
from segmentation.backends.mask_classification import MaskClassificationFamily

COMMIT: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")
SHA256: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
LOADED_FILES: tuple[str, ...] = ("model.safetensors", "config.json", "preprocessor_config.json")
RESEARCH: IntendedUse = IntendedUse(
    is_commercial=False,
    is_research_only=True,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=False,
)
COMMERCIAL: IntendedUse = dataclasses.replace(RESEARCH, is_commercial=True, is_research_only=False)
LABEL_DATASETS: dict[DatasetClassSet, DatasetTerms] = {
    DatasetClassSet.COCO80: DatasetTerms.COCO,
    DatasetClassSet.COCO_PANOPTIC: DatasetTerms.COCO,
    DatasetClassSet.ADE20K: DatasetTerms.ADE20K,
    DatasetClassSet.CITYSCAPES: DatasetTerms.CITYSCAPES,
}


def checking(intended_use: IntendedUse) -> ModelDownloader:
    return ModelDownloader(use_policy=UsePolicy(intended_use=intended_use))


@pytest.mark.parametrize("name", SEGMENTATION_PRESETS.names())
def test_every_preset_names_pinned_catalog_weights(name: str) -> None:
    settings: SegmentationModelSettings = SEGMENTATION_PRESETS.load(name)
    weights: ModelWeights = SEGMENTATION_WEIGHTS.get(settings.weights.name)
    assert isinstance(weights.files, HubSnapshot)
    snapshot: HubSnapshot = weights.files
    assert SEGMENTATION_WEIGHTS.get(snapshot.repository_id) == weights
    assert COMMIT.fullmatch(snapshot.revision)
    assert tuple(snapshot_file.path for snapshot_file in snapshot.files) == LOADED_FILES
    assert all(
        snapshot_file.sha256 is not None and SHA256.fullmatch(snapshot_file.sha256) for snapshot_file in snapshot.files
    )
    assert weights.weight_format is WeightFormat.SAFETENSORS
    assert settings.dataset_class_set is not None
    assert LABEL_DATASETS[settings.dataset_class_set] in weights.training_datasets


def test_every_catalog_checkpoint_has_a_preset() -> None:
    preset_weights: set[str] = {SEGMENTATION_PRESETS.load(name).weights.name for name in SEGMENTATION_PRESETS.names()}
    assert set(SEGMENTATION_WEIGHTS.names) == preset_weights
    with pytest.raises(UnknownModelError):
        SEGMENTATION_WEIGHTS.get("someone/unknown")


@pytest.mark.parametrize("name", SEGMENTATION_PRESETS.names())
def test_research_use_is_never_prohibited(name: str) -> None:
    weights: ModelWeights = SEGMENTATION_WEIGHTS.get(SEGMENTATION_PRESETS.load(name).weights.name)
    assert UseAssessment.of(weights.license, RESEARCH).permission is not Permission.PROHIBITED


def test_segformer_weights_are_for_research_only() -> None:
    settings: SegmentationModelSettings = SEGMENTATION_PRESETS.load("pixel_classification/segformer/ade20k_semantic_b0")
    with pytest.raises(UseRestrictionError) as raised:
        SegmentationModelLoader.load(settings, checking(COMMERCIAL))
    assert raised.value.assessment.permission is Permission.PROHIBITED
    assert "NVIDIA SegFormer license" in {
        restriction.license.short_title for restriction in raised.value.assessment.restrictions
    }


def test_dinov3_weights_carry_the_license_of_their_backbone() -> None:
    settings: SegmentationModelSettings = SEGMENTATION_PRESETS.load(
        "mask_classification/eomt_dinov3/coco_panoptic_small_640"
    )
    with pytest.raises(UseRestrictionError) as raised:
        SegmentationModelLoader.load(settings, checking(COMMERCIAL))
    assert "DINOv3 License" in {restriction.license.short_title for restriction in raised.value.assessment.restrictions}


def test_local_checkpoints_are_undeclared_unless_their_license_is_given(settings_factory: SettingsFactory) -> None:
    settings: SegmentationModelSettings = settings_factory(MaskClassificationFamily.EOMT)
    assert SegmentationModelLoader.load(settings).license == UNDECLARED_LICENSE
    licensed: SegmentationModelSettings = dataclasses.replace(
        settings, weights=dataclasses.replace(settings.weights, license=License.MIT)
    )
    assert SegmentationModelLoader.load(licensed, checking(COMMERCIAL)).license == License.MIT
