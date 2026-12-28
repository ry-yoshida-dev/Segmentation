import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import FAMILIES, SettingsFactory, random_images
from inference_engine import (
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    RuntimeKind,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from model_downloader import WeightsSettings
from PIL import Image
from tiny_checkpoints import Family

from segmentation import (
    DatasetClassSet,
    SegmentationExporter,
    SegmentationModel,
    SegmentationModelLoader,
    SegmentationModelSettings,
)
from segmentation.backends.checkpoint.export import ExportedSegmentationModels
from segmentation.backends.mask_classification import MaskClassificationFamily
from segmentation.backends.mask_classification.model import MaskClassificationModel
from segmentation.backends.pixel_classification import PixelClassificationFamily
from segmentation.backends.pixel_classification.model import PixelClassificationModel

URL: str = "localhost:8000"


def settings_of_export(
    settings: SegmentationModelSettings, directory: Path, runtime: RuntimeKind
) -> SegmentationModelSettings:
    return dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(directory)),
        execution=dataclasses.replace(
            settings.execution,
            runtime=runtime,
            onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
            triton_url=URL,
        ),
    )


def assert_same_outputs(model: SegmentationModel, expected: SegmentationModel) -> None:
    images: list[Image.Image] = [*random_images(), Image.new("RGB", (50, 50), (178, 178, 178))]
    assert isinstance(model, (MaskClassificationModel, PixelClassificationModel))
    assert isinstance(expected, (MaskClassificationModel, PixelClassificationModel))
    for batch_size in (1, 3):
        for rows, expected_rows in zip(
            model.checkpoint.run(images, batch_size), expected.checkpoint.run(images, batch_size), strict=True
        ):
            assert [row.row for row in rows] == [row.row for row in expected_rows]
            for name, values in expected_rows[0].values.items():
                np.testing.assert_allclose(rows[0].values[name].numpy(), values.numpy(), atol=2e-3)


@pytest.fixture(scope="module")
def onnx_exports(settings_factory: SettingsFactory, tmp_path_factory: pytest.TempPathFactory) -> dict[Family, Path]:
    directories: dict[Family, Path] = {}
    for family in FAMILIES:
        directories[family] = tmp_path_factory.mktemp(f"{family.value}_onnx")
        SegmentationExporter().export(settings_factory(family), directories[family])
    return directories


@pytest.mark.parametrize("family", FAMILIES)
def test_onnx_models_give_the_outputs_of_pytorch(
    settings_factory: SettingsFactory, onnx_exports: dict[Family, Path], family: Family
) -> None:
    settings: SegmentationModelSettings = settings_factory(family)
    directory: Path = onnx_exports[family]
    exported_models: ExportedSegmentationModels = ExportedSegmentationModels.read(directory)
    assert (exported_models.backend, exported_models.family, exported_models.runtime, exported_models.model) == (
        settings.backend,
        family.value,
        RuntimeKind.ONNX,
        "model.onnx",
    )
    assert_same_outputs(
        SegmentationModelLoader.load(settings_of_export(settings, directory, RuntimeKind.ONNX)),
        SegmentationModelLoader.load(settings),
    )


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_models_give_the_outputs_of_pytorch(
    monkeypatch: pytest.MonkeyPatch, settings_factory: SettingsFactory, tmp_path: Path, protocol: TritonProtocol
) -> None:
    settings: SegmentationModelSettings = settings_factory(MaskClassificationFamily.EOMT)
    SegmentationExporter().export(
        settings, tmp_path, OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="eomt")
    )
    server: InProcessTritonServer = InProcessTritonServer(
        tmp_path / ExportedSegmentationModels.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    triton: SegmentationModelSettings = settings_of_export(settings, tmp_path, RuntimeKind.TRITON)
    triton = dataclasses.replace(triton, execution=dataclasses.replace(triton.execution, triton_protocol=protocol))
    assert_same_outputs(SegmentationModelLoader.load(triton), SegmentationModelLoader.load(settings))
    assert set(server.requests) == {"eomt_model"}


def test_exports_load_with_their_own_runtime_and_family_only(
    settings_factory: SettingsFactory, onnx_exports: dict[Family, Path]
) -> None:
    settings: SegmentationModelSettings = settings_factory(MaskClassificationFamily.EOMT)
    directory: Path = onnx_exports[MaskClassificationFamily.EOMT]
    with pytest.raises(ValueError, match="exported for runtime"):
        SegmentationModelLoader.load(settings_of_export(settings, directory, RuntimeKind.TRITON))
    with pytest.raises(ValueError, match="exported from a segformer checkpoint of pixel_classification, not eomt"):
        SegmentationModelLoader.load(
            settings_of_export(settings, onnx_exports[PixelClassificationFamily.SEGFORMER], RuntimeKind.ONNX)
        )


def test_checkpoints_whose_export_could_not_be_loaded_are_refused(
    settings_factory: SettingsFactory, tmp_path: Path
) -> None:
    settings: SegmentationModelSettings = settings_factory(PixelClassificationFamily.SEGFORMER)
    with pytest.raises(ValueError, match="do not match the classes of ade20k"):
        SegmentationExporter().export(
            dataclasses.replace(settings, dataset_class_set=DatasetClassSet.ADE20K), tmp_path / "export"
        )
    with pytest.raises(ValueError, match="runtime"):
        SegmentationExporter().export(settings_of_export(settings, tmp_path, RuntimeKind.ONNX), tmp_path / "export")
    assert not (tmp_path / "export").exists()
