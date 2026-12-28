import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from array_type import BoolArray, Int32Array
from hugging_face_account import HubSettings
from image_tools import ImageSize
from license_kit import UNDECLARED_LICENSE
from model_downloader import ModelDownloader
from PIL import Image
from segmentation_format import CocoPanopticClass

from segmentation import PanopticResult, SegmentationModel, SegmentationModelLoader, SegmentationModelSettings
from segmentation.cli import SegmentCommand
from segmentation.cli.result_file_writer import ResultFileWriter
from segmentation.cli.run_length_encoder import RunLengthEncoder
from segmentation.results.raw import ImagePrediction, MaskPlacement, QueryPrediction

PRESET: str = "mask_classification/eomt/coco_panoptic_small_640"


class HalvesModel(SegmentationModel):
    """
    Finds a person in the left half of every image and sky in the right one.
    """

    received_settings: ClassVar[list[SegmentationModelSettings]] = []
    received_downloaders: ClassVar[list[ModelDownloader | None]] = []

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def check_image_size(self, image_size: ImageSize) -> None:
        if image_size.height == 1:
            raise ValueError("too elongated")

    def predict(
        self, images: Sequence[Image.Image] | Sequence[torch.Tensor], image_sizes: Sequence[ImageSize]
    ) -> list[ImagePrediction]:
        class_scores: torch.Tensor = torch.zeros((2, len(CocoPanopticClass)))
        class_scores[0, CocoPanopticClass.PERSON] = 1.0
        class_scores[1, CocoPanopticClass.SKY_OTHER_MERGED] = 0.875
        mask_logits: torch.Tensor = torch.full((2, 4, 8), -30.0)
        mask_logits[0, :, :4] = 30.0
        mask_logits[1, :, 4:] = 30.0
        return [
            QueryPrediction(
                class_scores=class_scores,
                no_object_scores=torch.zeros(2),
                mask_logits=mask_logits,
                is_mask_scored=True,
                placement=MaskPlacement(image_size=size),
            )
            for size in image_sizes
        ]


@pytest.fixture(autouse=True)
def halves_model(monkeypatch: pytest.MonkeyPatch) -> None:
    HalvesModel.received_settings = []
    HalvesModel.received_downloaders = []

    def load(settings: SegmentationModelSettings, model_downloader: ModelDownloader | None = None) -> HalvesModel:
        HalvesModel.received_settings.append(settings)
        HalvesModel.received_downloaders.append(model_downloader)
        return HalvesModel(settings=settings, class_set=CocoPanopticClass, license=UNDECLARED_LICENSE)

    monkeypatch.setattr(SegmentationModelLoader, "load", load)


def write_images(directory: Path, names: Sequence[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (8, 4)).save(directory / name)


def run(*arguments: object) -> tuple[str, str]:
    output: io.StringIO = io.StringIO()
    warnings: io.StringIO = io.StringIO()
    SegmentCommand.run([str(argument) for argument in arguments], output, warnings)
    return output.getvalue(), warnings.getvalue()


def test_list_presets() -> None:
    output, _ = run("--list-presets")
    assert PRESET in output.splitlines()


def test_panoptic_segments_are_written_as_a_map_and_a_list(tmp_path: Path) -> None:
    write_images(tmp_path / "in", ["a.png", "b.jpg"])
    output, warnings = run(tmp_path / "in", "--preset", PRESET, "--output-directory", tmp_path / "out")
    assert warnings == ""
    assert output.splitlines()[0].endswith("a.png: 2 segments (1 person, 1 sky other merged)")
    document: object = json.loads((tmp_path / "out" / "a.json").read_text(encoding="utf-8"))
    assert document == {
        "image": str(tmp_path / "in" / "a.png"),
        "width": 8,
        "height": 4,
        "task": "panoptic",
        "class_set": "coco_panoptic",
        "segments": [
            {
                "id": 1,
                "class_name": "person",
                "class_index": 0,
                "category_id": 1,
                "is_thing": True,
                "confidence": 1.0,
                "area": 16,
            },
            {
                "id": 2,
                "class_name": "sky other merged",
                "class_index": CocoPanopticClass.SKY_OTHER_MERGED.value,
                "category_id": 187,
                "is_thing": False,
                "confidence": 0.875,
                "area": 16,
            },
        ],
    }
    with Image.open(tmp_path / "out" / "a.png") as segment_map:
        assert np.asarray(segment_map)[0].tolist() == [1, 1, 1, 1, 2, 2, 2, 2]


@pytest.mark.parametrize("batch_size", [1, 2, 10])
def test_images_that_cannot_be_used_are_skipped_and_the_others_keep_their_results(
    tmp_path: Path, batch_size: int
) -> None:
    write_images(tmp_path / "in", ["a.png", "d.png"])
    Image.new("RGB", (900, 1)).save(tmp_path / "in" / "b.png")
    (tmp_path / "in" / "c.png").write_bytes(b"broken")
    Image.new("RGB", (16, 4)).save(tmp_path / "in" / "e.png")
    output, warnings = run(
        *(tmp_path / "in", "--preset", PRESET, "--output-directory", tmp_path / "out", "--batch-size", batch_size)
    )
    assert [Path(line.split(":")[0]).name for line in output.splitlines()] == ["a.png", "d.png", "e.png"]
    assert "b.png: too elongated" in warnings
    assert warnings.endswith("skipped 2 of 5 image files.\n")
    assert sorted(path.name for path in (tmp_path / "out").glob("*.json")) == ["a.json", "d.json", "e.json"]
    assert json.loads((tmp_path / "out" / "e.json").read_text(encoding="utf-8"))["width"] == 16


def test_a_panoptic_model_writes_the_task_asked_for(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    arguments: list[object] = [tmp_path / "a.png", "--preset", PRESET, "--output-directory", tmp_path / "out"]
    output, _ = run(*arguments, "--task", "semantic")
    assert output.endswith("a.png: 2 classes (person, sky other merged)\n")
    with Image.open(tmp_path / "out" / "a.png") as class_map:
        assert set(np.asarray(class_map).ravel().tolist()) == {1, CocoPanopticClass.SKY_OTHER_MERGED.value + 1}
    output, _ = run(*arguments, "--task", "instance", "--classes", "person", "--max-instances", "5")
    assert output.endswith("a.png: 1 instances (1 person)\n")
    document: object = json.loads((tmp_path / "out" / "a.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    assert document["instances"][0]["box_xyxy"] == [0.0, 0.0, 4.0, 4.0]
    assert document["instances"][0]["mask"] == {"size": [4, 8], "counts": [0, 16, 16]}


def test_hub_options_and_overrides_reach_the_loader(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        *(tmp_path / "a.png", "--preset", PRESET, "--output-directory", tmp_path / "out"),
        *("--offline", "--hub-cache-directory", tmp_path / "cache", "--batch-size", "2"),
        *("--confidence-threshold", "0.3"),
    )
    assert HalvesModel.received_downloaders == [
        ModelDownloader(hub_settings=HubSettings(cache_directory=str(tmp_path / "cache"), is_offline=True))
    ]
    (settings,) = HalvesModel.received_settings
    assert settings.execution.batch_size == 2
    assert settings.post_processing.panoptic.confidence_threshold == 0.3


def test_weights_are_described_by_options(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        *(tmp_path / "a.png", "--output-directory", tmp_path / "out", "--weights", "someone/model"),
        *("--backend", "mask_classification", "--parameters", "family=eomt", "stuff_class_names=[sky]"),
        *("--trained-task", "panoptic"),
    )
    (settings,) = HalvesModel.received_settings
    assert settings.weights.name == "someone/model"
    assert settings.dataset_class_set is None


@pytest.mark.parametrize("task", ["semantic", "panoptic"])
def test_an_image_is_never_replaced_by_its_map(tmp_path: Path, capsys: pytest.CaptureFixture[str], task: str) -> None:
    write_images(tmp_path, ["a.jpg", "b.png"])
    before: bytes = (tmp_path / "b.png").read_bytes()
    with pytest.raises(SystemExit):
        run(tmp_path, "--preset", PRESET, "--output-directory", tmp_path, "--task", task)
    assert "b.png would replace the image" in capsys.readouterr().err
    assert (tmp_path / "b.png").read_bytes() == before
    assert not (tmp_path / "a.json").exists()
    run(tmp_path, "--preset", PRESET, "--output-directory", tmp_path, "--task", "instance")
    assert (tmp_path / "b.png").read_bytes() == before
    assert (tmp_path / "b.json").exists()


def test_a_map_of_more_segments_than_a_byte_counts_keeps_every_id(tmp_path: Path) -> None:
    segment_map: Int32Array = np.arange(-1, 299, dtype=np.int32).reshape(15, 20)
    result: PanopticResult = PanopticResult(
        segment_map=segment_map,
        confidences=np.ones(299),
        class_indices=np.zeros(299, dtype=np.int64),
        class_set=CocoPanopticClass,
    )
    ResultFileWriter.write(tmp_path, "a.jpg", result, None)
    with Image.open(tmp_path / "a.png") as written:
        np.testing.assert_array_equal(np.asarray(written), segment_map + 1)


@pytest.mark.parametrize(("name", "is_symbolic"), [("a.png", True), ("a.json", False)])
def test_no_written_file_replaces_an_image_through_a_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, is_symbolic: bool
) -> None:
    write_images(tmp_path / "in", ["a.png", "b.png"])
    (tmp_path / "out").mkdir()
    image: Path = tmp_path / "in" / "b.png"
    (os.symlink if is_symbolic else os.link)(image, tmp_path / "out" / name)
    before: bytes = image.read_bytes()
    with pytest.raises(SystemExit):
        run(tmp_path / "in", "--preset", PRESET, "--output-directory", tmp_path / "out")
    assert f"{name} would replace the image" in capsys.readouterr().err
    assert image.read_bytes() == before


def test_an_output_directory_that_is_a_file_is_refused_before_the_model_is_loaded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_images(tmp_path, ["a.png"])
    (tmp_path / "out").touch()
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--preset", PRESET, "--output-directory", tmp_path / "out")
    assert "is not a directory" in capsys.readouterr().err
    assert HalvesModel.received_settings == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (RuntimeError("CUDA was requested but is not available."), "CUDA was requested"),
        (FileNotFoundError(2, "No such file", "weights"), "No such file"),
        (KeyError("no classes named x"), "error: no classes named x"),
    ],
)
def test_a_model_that_cannot_be_loaded_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception, message: str
) -> None:
    def load(*_: object) -> None:
        raise error

    monkeypatch.setattr(SegmentationModelLoader, "load", load)
    write_images(tmp_path, ["a.png"])
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--preset", PRESET, "--output-directory", tmp_path / "out")
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_configuration_that_is_no_yaml_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_images(tmp_path, ["a.png"])
    (tmp_path / "bad.yaml").write_text("model: [a\n  b: {", encoding="utf-8")
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--config", tmp_path / "bad.yaml", "--output-directory", tmp_path / "out")
    assert "while parsing" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "exactly one of"),
        (["--preset", "unknown"], "unknown"),
        (["--weights", "x"], "needs --backend"),
        (["--preset", PRESET, "--backend", "mask_classification"], "only apply to --weights"),
        (["--preset", PRESET, "--task", "semantic", "--confidence-threshold", "0.5"], "does not apply"),
        (["--preset", PRESET, "--classes", "person"], "do not apply to panoptic"),
        (["--preset", PRESET, "--task", "instance", "--classes", "unicorn"], "unicorn"),
        (["--preset", "mask_classification/rf_detr/coco_instance_nano", "--task", "panoptic"], "trained for instance"),
    ],
)
def test_invalid_arguments_are_reported_before_anything_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str], message: str
) -> None:
    write_images(tmp_path, ["a.png"])
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--output-directory", tmp_path / "out", *options)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("seed", range(4))
def test_run_lengths_restore_the_mask(seed: int) -> None:
    mask: BoolArray = np.random.default_rng(seed).random((5, 7)) < 0.5
    encoded: dict[str, list[int]] = RunLengthEncoder.encode(mask)
    values: BoolArray = np.arange(len(encoded["counts"])) % 2 == 1
    np.testing.assert_array_equal(np.repeat(values, encoded["counts"]).reshape((5, 7), order="F"), mask)
    assert encoded["size"] == [5, 7]


def test_full_and_empty_masks_are_encoded() -> None:
    assert RunLengthEncoder.encode(np.ones((2, 3), dtype=np.bool_))["counts"] == [0, 6]
    assert RunLengthEncoder.encode(np.zeros((2, 3), dtype=np.bool_))["counts"] == [6]
