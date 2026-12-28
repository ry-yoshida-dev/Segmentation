import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from huggingface_hub import constants
from huggingface_hub.utils import _auth  # pyright: ignore[reportPrivateUsage]
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from tiny_checkpoints import Family, save_checkpoint

from segmentation import (
    DatasetClassSet,
    InstancePostProcessing,
    PanopticPostProcessing,
    PostProcessing,
    SegmentationBackend,
    SegmentationModelSettings,
    SegmentationTask,
)
from segmentation.backends.mask_classification import MaskClassificationFamily
from segmentation.backends.pixel_classification import PixelClassificationFamily

ID2LABEL_DIRECTORY: Path = Path(__file__).parent / "data" / "id2label"
TOKEN_VARIABLES: tuple[str, ...] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_OIDC_RESOURCE", "HF_OIDC_ID_TOKEN")
FAMILIES: list[Family] = [*MaskClassificationFamily, *PixelClassificationFamily]

type SettingsFactory = Callable[[Family], SegmentationModelSettings]


@pytest.fixture(autouse=True)
def isolated_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the stored login to a temporary folder and hide tokens of the environment, so no real token is read."""
    login_directory: Path = tmp_path / "login"
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(login_directory / "token"))
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(login_directory / "stored_tokens"))
    monkeypatch.setattr(_auth, "_OAUTH_REFRESH_CACHE", None)
    for name in TOKEN_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return login_directory


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-pretrained", action="store_true", help="run tests downloading real model weights (marker pretrained)"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-pretrained"):
        return
    skip_pretrained: pytest.MarkDecorator = pytest.mark.skip(reason="needs --run-pretrained")
    for item in items:
        if "pretrained" in item.keywords:
            item.add_marker(skip_pretrained)


def load_id2label(name: str) -> dict[int, str]:
    """
    Read the ``id2label`` of a real checkpoint saved under ``data/id2label``.
    """
    document: object = json.loads((ID2LABEL_DIRECTORY / f"{name}.json").read_text(encoding="utf-8"))
    return {int(key): label for key, label in cast(dict[str, str], document).items()}


def random_images() -> list[Image.Image]:
    """
    Make images of noise: two of one size, a tall and a square one.
    """
    generator: np.random.Generator = np.random.default_rng(0)
    return [
        Image.fromarray(generator.integers(0, 256, (height, width, 3), dtype=np.uint8))
        for height, width in ((60, 80), (90, 40), (60, 80), (50, 50))
    ]


def settings_of(family: Family, directory: Path) -> SegmentationModelSettings:
    """
    Build the settings of a checkpoint of ``settings_factory``, with thresholds a random model passes.
    """
    task: SegmentationTask
    dataset: DatasetClassSet
    if family is MaskClassificationFamily.RF_DETR:
        task, dataset = SegmentationTask.INSTANCE, DatasetClassSet.COCO80
    elif isinstance(family, MaskClassificationFamily):
        task, dataset = SegmentationTask.PANOPTIC, DatasetClassSet.CITYSCAPES
    else:
        task, dataset = SegmentationTask.SEMANTIC, DatasetClassSet.CITYSCAPES
    return SegmentationModelSettings(
        backend=SegmentationBackend.MASK_CLASSIFICATION
        if isinstance(family, MaskClassificationFamily)
        else SegmentationBackend.PIXEL_CLASSIFICATION,
        parameters={"family": family.value},
        weights=WeightsSettings(name=str(directory)),
        task=task,
        dataset_class_set=dataset,
        post_processing=PostProcessing(
            instance=InstancePostProcessing(confidence_threshold=0.0, max_instances=8),
            panoptic=PanopticPostProcessing(confidence_threshold=0.0, mask_threshold=0.3, overlap_threshold=0.0),
        ),
        execution=RuntimeSettings(device=Device.CPU, batch_size=3),
    )


@pytest.fixture(scope="session")
def settings_factory(tmp_path_factory: pytest.TempPathFactory) -> SettingsFactory:
    """
    Give settings that name a tiny random checkpoint of a family, each saved once per session.
    """
    directories: dict[Family, Path] = {}

    def factory(family: Family) -> SegmentationModelSettings:
        if family not in directories:
            labels: str = "coco80_category_ids" if family is MaskClassificationFamily.RF_DETR else "cityscapes"
            directories[family] = save_checkpoint(family, load_id2label(labels), tmp_path_factory.mktemp(family.value))
        return settings_of(family, directories[family])

    return factory
