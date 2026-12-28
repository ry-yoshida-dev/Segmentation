from dataclasses import replace
from pathlib import Path

import pytest
from dictconfig_handler import DictConfigHandler
from hydra import compose, initialize_config_dir
from inference_engine import Precision, RuntimeSettings
from omegaconf import DictConfig, OmegaConf

import segmentation
from segmentation import (
    SEGMENTATION_PRESETS,
    InstancePostProcessing,
    PanopticPostProcessing,
    PostProcessing,
    SegmentationConfig,
    SegmentationModelSettings,
    SemanticPostProcessing,
)
from segmentation.visualization import ColorMode

PRESET_DIRECTORY: Path = Path(segmentation.__file__).parent / "config"
APPLICATION_CONFIG: str = """\
defaults:
  - config@_global_: mask_classification/eomt/coco_panoptic_small_640
  - _self_

hydra:
  searchpath:
    - pkg://segmentation

model_downloader:
  hub_settings:
    is_offline: false

visualizer:
  style:
    palette:
      preset: okabe_ito
    color_mode: by_region
"""


@pytest.mark.parametrize("name", SEGMENTATION_PRESETS.names())
def test_every_preset_states_every_field_and_the_defaults(name: str) -> None:
    cfg: object = OmegaConf.load(PRESET_DIRECTORY / f"{name}.yaml")
    assert isinstance(cfg, DictConfig)
    settings: SegmentationModelSettings = DictConfigHandler(cfg=cfg).build_dataclass(
        SegmentationModelSettings, key="model"
    )
    assert settings == SEGMENTATION_PRESETS.load(name)
    assert settings.post_processing == PostProcessing()
    assert replace(settings.execution, batch_size=8) == RuntimeSettings(batch_size=8)
    assert set(OmegaConf.select(cfg, "model")) == set(SegmentationModelSettings.__dataclass_fields__)
    assert name.split("/")[:2] == [settings.backend.value, settings.parameters["family"]]
    assert f"_{settings.task.value}_" in name


def test_hydra_composes_a_preset_with_command_line_overrides(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(APPLICATION_CONFIG, encoding="utf-8")
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg: DictConfig = compose(
            config_name="config",
            overrides=[
                "config@_global_=mask_classification/rf_detr/coco_instance_nano",
                "model.post_processing.instance.class_names=[person,car]",
                "model.execution.precision=float16",
                "model_downloader.hub_settings.is_offline=true",
            ],
        )
    config: SegmentationConfig = SegmentationConfig.from_config(cfg)
    assert config.model.weights.name == "rf-detr-seg-nano"
    assert config.model.post_processing.instance.class_names == ("person", "car")
    assert config.model.execution.precision is Precision.FLOAT16
    assert config.model_downloader.hub_settings.is_offline
    assert config.model_downloader.use_policy is None
    assert config.visualizer.style.color_mode is ColorMode.BY_REGION
    assert config.visualizer.build().style == config.visualizer.style


def test_a_use_policy_is_a_section_of_its_own() -> None:
    cfg: DictConfig = OmegaConf.create(
        {
            "model": OmegaConf.select(
                OmegaConf.load(PRESET_DIRECTORY / "pixel_classification" / "segformer" / "ade20k_semantic_b0.yaml"),
                "model",
            ),
            "use_policy": {
                "intended_use": {
                    "is_commercial": True,
                    "is_research_only": False,
                    "is_used_for_ai_training": False,
                    "is_modified": False,
                    "is_combined": True,
                    "is_redistributed": True,
                    "is_offered_over_network": False,
                }
            },
        }
    )
    config: SegmentationConfig = SegmentationConfig.from_config(cfg)
    assert config.model_downloader.use_policy is not None
    assert config.model_downloader.use_policy.intended_use.is_commercial


def test_invalid_post_processing_is_refused() -> None:
    with pytest.raises(ValueError, match="score_threshold"):
        SemanticPostProcessing(score_threshold=1.5)
    with pytest.raises(ValueError, match="confidence_threshold"):
        InstancePostProcessing(confidence_threshold=-0.1)
    with pytest.raises(ValueError, match="max_instances"):
        InstancePostProcessing(max_instances=0)
    with pytest.raises(ValueError, match="repeat"):
        InstancePostProcessing(class_names=("car", "car"))
    with pytest.raises(ValueError, match="overlap_threshold"):
        PanopticPostProcessing(overlap_threshold=2.0)
