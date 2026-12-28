import dataclasses
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import UInt8Array
from conftest import FAMILIES, SettingsFactory, load_id2label, random_images, settings_of
from image_container import ArrayImageContainer, ChannelOrder
from image_tools import ImageSize
from inference_engine import Device
from license_kit import UNDECLARED_LICENSE
from PIL import Image
from segmentation_format import CityscapesClass
from tiny_checkpoints import INPUT_SIZE, Family, save_checkpoint

from segmentation import (
    InstancePostProcessing,
    InstanceResult,
    InstanceSegmenter,
    PanopticResult,
    PanopticSegmenter,
    SegmentationExporter,
    SegmentationModel,
    SegmentationModelLoader,
    SegmentationModelSettings,
    SegmentationTask,
    SemanticResult,
    SemanticSegmenter,
)
from segmentation.backends.mask_classification import MaskClassificationFamily
from segmentation.backends.pixel_classification import PixelClassificationFamily
from segmentation.results.raw import ImagePrediction, PixelPrediction


class ConstantModel(SegmentationModel):
    """
    An own model with nothing but the methods it must have, which gives every pixel the first class.
    """

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def predict(
        self, images: Sequence[Image.Image] | Sequence[torch.Tensor], image_sizes: Sequence[ImageSize]
    ) -> list[ImagePrediction]:
        class_maps: torch.Tensor = torch.zeros((len(self.class_set), 1, 1))
        class_maps[0] = 1.0
        return [
            PixelPrediction(class_maps=class_maps, is_softmax_scored=False, image_size=size) for size in image_sizes
        ]


type Result = SemanticResult | InstanceResult | PanopticResult
type AnySegmenter = SemanticSegmenter | InstanceSegmenter | PanopticSegmenter


def segmenters_of(model: SegmentationModel) -> list[AnySegmenter]:
    segmenters: dict[SegmentationTask, type[AnySegmenter]] = {
        SegmentationTask.SEMANTIC: SemanticSegmenter,
        SegmentationTask.INSTANCE: InstanceSegmenter,
        SegmentationTask.PANOPTIC: PanopticSegmenter,
    }
    return [segmenters[task](model) for task in sorted(model.settings.task.provided_tasks)]


def assert_same(results: Sequence[Result], expected: Sequence[Result], tolerance: float) -> None:
    for result, reference in zip(results, expected, strict=True):
        assert result.image_size == reference.image_size
        if isinstance(result, SemanticResult) and isinstance(reference, SemanticResult):
            assert (result.class_map == reference.class_map).mean() > 1 - 100 * tolerance
            np.testing.assert_allclose(result.scores, reference.scores, atol=tolerance)
            continue
        assert not isinstance(result, SemanticResult)
        assert not isinstance(reference, SemanticResult)
        assert result.class_names == reference.class_names
        np.testing.assert_allclose(result.confidences, reference.confidences, atol=tolerance)
        if isinstance(result, InstanceResult) and isinstance(reference, InstanceResult):
            assert (result.masks == reference.masks).mean() > 1 - 100 * tolerance
        if isinstance(result, PanopticResult) and isinstance(reference, PanopticResult):
            assert (result.segment_map == reference.segment_map).mean() > 1 - 100 * tolerance


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_segments_images_of_any_size_in_every_task_it_has(
    settings_factory: SettingsFactory, family: Family
) -> None:
    images: list[Image.Image] = random_images()
    model: SegmentationModel = SegmentationModelLoader.load(settings_factory(family))
    for segmenter in segmenters_of(model):
        results: list[Result] = list(segmenter.segment_images(images))
        assert [(result.image_size.width, result.image_size.height) for result in results] == [
            image.size for image in images
        ]
        alone: list[Result] = [segmenter.segment(image) for image in images]
        assert_same(results, alone, 1e-4)
        assert any(isinstance(result, SemanticResult) or len(result) > 0 for result in results)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", [Device.CPU, Device.MPS, Device.CUDA])
def test_tensors_on_a_device_give_the_results_of_images(
    settings_factory: SettingsFactory, family: Family, device: Device
) -> None:
    if (device is Device.MPS and not torch.backends.mps.is_available()) or (
        device is Device.CUDA and not torch.cuda.is_available()
    ):
        pytest.skip(f"no {device}")
    settings: SegmentationModelSettings = settings_factory(family)
    settings = dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, device=device))
    images: list[Image.Image] = random_images()
    tensors: list[torch.Tensor] = [
        torch.from_numpy(np.array(image)).permute(2, 0, 1).to(torch.device(device)) for image in images
    ]
    for segmenter in segmenters_of(SegmentationModelLoader.load(settings)):
        on_device: list[Result] = [result.to_result() for result in segmenter.segment_tensors(tensors)]
        assert_same(on_device, list(segmenter.segment_images(images)), 1e-4)


def test_windows_of_wide_and_tall_images_are_joined(tmp_path: Path) -> None:
    family: MaskClassificationFamily = MaskClassificationFamily.EOMT
    directory: Path = save_checkpoint(family, load_id2label("cityscapes"), tmp_path / "split", is_split=True)
    settings: SegmentationModelSettings = dataclasses.replace(
        settings_of(family, directory), task=SegmentationTask.SEMANTIC
    )
    segmenter: SemanticSegmenter = SemanticSegmenter(SegmentationModelLoader.load(settings))
    generator: np.random.Generator = np.random.default_rng(0)
    images: list[Image.Image] = [
        Image.fromarray(generator.integers(0, 256, (height, width, 3), dtype=np.uint8))
        for height, width in ((64, 200), (150, 64), (INPUT_SIZE, INPUT_SIZE))
    ]
    together: list[SemanticResult] = segmenter.segment_images(images)
    assert_same(together, [segmenter.segment(image) for image in images], 1e-4)
    assert all((result.class_map != SemanticResult.NO_CLASS).all() for result in together)
    assert segmenter.segment(Image.new("RGB", (32, 1))).image_size.width == 32
    with pytest.raises(ValueError, match="33x1 is too elongated for the model, which runs windows"):
        segmenter.segment(Image.new("RGB", (33, 1)))
    with pytest.raises(ValueError, match="splits images into windows"):
        SegmentationModelLoader.load(dataclasses.replace(settings, task=SegmentationTask.PANOPTIC))
    with pytest.raises(ValueError, match="splits images into windows"):
        SegmentationExporter().export(
            dataclasses.replace(settings, task=SegmentationTask.PANOPTIC), tmp_path / "export"
        )


def test_a_segmenter_needs_a_model_trained_for_its_task(settings_factory: SettingsFactory) -> None:
    pixels: SegmentationModel = SegmentationModelLoader.load(settings_factory(PixelClassificationFamily.SEGFORMER))
    with pytest.raises(ValueError, match="trained for semantic segmentation, not panoptic"):
        PanopticSegmenter(pixels)
    objects: SegmentationModel = SegmentationModelLoader.load(settings_factory(MaskClassificationFamily.RF_DETR))
    with pytest.raises(ValueError, match="trained for instance segmentation, not semantic"):
        SemanticSegmenter(objects)


def test_classes_to_find_are_checked_at_the_call(settings_factory: SettingsFactory) -> None:
    segmenter: InstanceSegmenter = InstanceSegmenter(
        SegmentationModelLoader.load(settings_factory(MaskClassificationFamily.EOMT))
    )
    image: Image.Image = random_images()[0]
    result: InstanceResult = segmenter.segment(
        image, InstancePostProcessing(confidence_threshold=0.0, class_names=("person", "car"))
    )
    assert set(result.class_names) <= {"person", "car"}
    assert len(result) > 0
    with pytest.raises(KeyError, match="unicorn"):
        segmenter.iter_segment_images([image], InstancePostProcessing(class_names=("unicorn",)))
    with pytest.raises(ValueError, match="stuff has no instances"):
        segmenter.iter_segment_images([image], InstancePostProcessing(class_names=("sky",)))


def test_a_stream_may_reuse_the_array_of_a_frame(settings_factory: SettingsFactory) -> None:
    segmenter: SemanticSegmenter = SemanticSegmenter(
        SegmentationModelLoader.load(settings_factory(PixelClassificationFamily.SEGFORMER))
    )
    images: list[Image.Image] = [image for image in random_images() if image.size == (80, 60)]

    def frames() -> Iterator[ArrayImageContainer]:
        buffer: UInt8Array = np.empty((60, 80, 3), dtype=np.uint8)
        for image in images:
            buffer[:] = np.asarray(image)
            yield ArrayImageContainer(buffer, ChannelOrder.RGB)

    expected: list[SemanticResult] = segmenter.segment_images(images)
    assert len(expected) == 2
    assert_same(list(segmenter.iter_segment_images(frames())), expected, 1e-4)


@pytest.mark.parametrize(
    ("image", "message"),
    [(Image.new("I;16", (8, 8)), "high-bit-depth"), (Image.new("RGB", (1000, 2)), "1000x2 is too elongated")],
)
def test_every_image_is_checked_before_the_first_is_segmented(
    settings_factory: SettingsFactory, monkeypatch: pytest.MonkeyPatch, image: Image.Image, message: str
) -> None:
    model: SegmentationModel = SegmentationModelLoader.load(settings_factory(MaskClassificationFamily.EOMT))

    def predict(*_: object) -> None:
        pytest.fail("an image was segmented")

    monkeypatch.setattr(type(model), "predict", predict)
    with pytest.raises(ValueError, match=message):
        SemanticSegmenter(model).segment_images([*random_images(), image])


def test_an_own_model_takes_images_of_any_size_unless_it_checks_them(settings_factory: SettingsFactory) -> None:
    model: ConstantModel = ConstantModel(
        settings=settings_factory(PixelClassificationFamily.SEGFORMER),
        class_set=CityscapesClass,
        license=UNDECLARED_LICENSE,
    )
    results: list[SemanticResult] = SemanticSegmenter(model).segment_images([Image.new("RGB", (5000, 1))])
    assert [(result.class_map == 0).all() for result in results] == [True]


def test_no_images_give_no_results(settings_factory: SettingsFactory) -> None:
    segmenter: SemanticSegmenter = SemanticSegmenter(
        SegmentationModelLoader.load(settings_factory(PixelClassificationFamily.SEGFORMER))
    )
    assert segmenter.segment_images([]) == []
    assert segmenter.segment_tensors([]) == []
    assert list(segmenter.iter_segment_tensors([])) == []


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        (torch.zeros((3, 8, 8), dtype=torch.uint8), "batch tensor"),
        ([torch.zeros((1, 8, 8), dtype=torch.uint8)], "shape"),
        ([torch.zeros((3, 8, 8))], "uint8"),
        ([torch.zeros((3, 8, 8), dtype=torch.uint8), torch.zeros((3, 8, 8), dtype=torch.uint8, device="meta")], "one"),
    ],
)
def test_invalid_tensors_are_refused(
    settings_factory: SettingsFactory, tensors: torch.Tensor | list[torch.Tensor], message: str
) -> None:
    segmenter: SemanticSegmenter = SemanticSegmenter(
        SegmentationModelLoader.load(settings_factory(PixelClassificationFamily.SEGFORMER))
    )
    with pytest.raises(ValueError, match=message):
        segmenter.iter_segment_tensors(tensors)
