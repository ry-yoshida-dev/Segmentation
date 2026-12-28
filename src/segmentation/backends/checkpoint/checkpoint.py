from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Self

import torch
from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import PreTrainedConfig
from transformers.image_processing_utils import BaseImageProcessor

from ...settings.model import SegmentationModelSettings
from ...tasks import SegmentationTask
from ..weights import SEGMENTATION_WEIGHTS
from .export import ExportedSegmentationModels
from .family import CheckpointFamily
from .label_columns import LabelColumns
from .module import SegmentationModule
from .pixel_batch import PixelBatch
from .row_outputs import RowOutputs


@dataclass(frozen=True, eq=False, kw_only=True)
class SegmentationCheckpoint:
    """
    A ``transformers`` checkpoint, or its export, ready to run: what the models of both backends share.

    The checkpoint's image processor prepares the images on the device the PyTorch model runs on, and a ``ModelRuntime``
    (PyTorch, ONNX Runtime or Triton) runs the network, whose outputs stay on the device the runtime leaves them on.

    Attributes
    ----------
    processor : BaseImageProcessor
        Image processor of the checkpoint.
    runtime : ModelRuntime
        Network from ``pixel_values`` to the outputs of its family, as ``SegmentationModule`` defines it.
    label_columns : LabelColumns
        Class of each column of the classifier.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    """

    CROP_PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((48, 16), (16, 48))
    """Width and height of the images ``checked_processor`` tries: long ones, and smaller than any model input."""

    processor: BaseImageProcessor
    runtime: ModelRuntime
    label_columns: LabelColumns
    license: LicenseExpression

    @classmethod
    def load(
        cls,
        settings: SegmentationModelSettings,
        family: CheckpointFamily,
        model_downloader: ModelDownloader,
        stuff_class_names: Collection[str] = (),
    ) -> Self:
        """
        Load the checkpoint of ``settings.weights`` with ``runtime`` ``PYTORCH``, else the export directory it names.

        The use is checked before anything is downloaded, for an export against the licensing of the checkpoint it was
        made from; the configuration is checked before the weights are loaded, from safetensors files unless
        ``weights.is_pickle_allowed``.

        Parameters
        ----------
        settings : SegmentationModelSettings
            Settings of the model.
        family : CheckpointFamily
            Family the checkpoint must belong to.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.
        stuff_class_names : Collection[str]
            Which classes are stuff, for a checkpoint of its own classes.

        Returns
        -------
        Self
            Loaded checkpoint.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the family has no models for ``settings.task``, the checkpoint or export is of another family, the export
            was made for another runtime, the labels do not match ``dataset_class_set``, ``checked_processor`` rejects
            the image processor, or a license or a revision is given for a catalog checkpoint or its export.
        OSError
            If the checkpoint cannot be found or has no weights in a form that may be read.
        """
        cls.check_task(settings, family)
        if settings.execution.runtime is not RuntimeKind.PYTORCH:
            return cls._load_export(settings, family, model_downloader, stuff_class_names)
        location: TransformersLocation = model_downloader.locate(SEGMENTATION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        label_columns: LabelColumns = cls.checked_label_columns(loader, settings, family, stuff_class_names)
        return cls(
            processor=cls.checked_processor(loader, settings),
            runtime=TorchModelRuntime(
                SegmentationModule(loader.load_model(family.model_class), family.output_names),
                TorchDevicePlacement(settings.execution.device, settings.execution.precision),
                SegmentationModule.INPUT_NAMES,
                family.output_names,
            ),
            label_columns=label_columns,
            license=location.license,
        )

    @staticmethod
    def check_task(settings: SegmentationModelSettings, family: CheckpointFamily) -> None:
        """
        Reject a task the family has no models for.

        Parameters
        ----------
        settings : SegmentationModelSettings
            Settings naming the task.
        family : CheckpointFamily
            Family of the checkpoint.

        Raises
        ------
        ValueError
            If ``settings.task`` is not among ``family.tasks``.
        """
        if settings.task not in family.tasks:
            tasks: list[str] = sorted(task.value for task in family.tasks)
            raise ValueError(f"{family.value} models are for {tasks}. got task {settings.task}")

    @staticmethod
    def checked_label_columns(
        loader: TransformersLoader,
        settings: SegmentationModelSettings,
        family: CheckpointFamily,
        stuff_class_names: Collection[str],
    ) -> LabelColumns:
        """
        Read the configuration of a checkpoint, and check that it is of the family and has the classes of the settings.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.
        settings : SegmentationModelSettings
            Settings naming the dataset.
        family : CheckpointFamily
            Family the checkpoint must belong to.
        stuff_class_names : Collection[str]
            Which classes are stuff, for a checkpoint of its own classes.

        Returns
        -------
        LabelColumns
            Class of each column of the classifier.

        Raises
        ------
        ValueError
            If the checkpoint is of another architecture or its labels do not match ``dataset_class_set``.
        """
        configuration: Mapping[str, object] = loader.load_configuration()
        config_class: type[PreTrainedConfig] | None = family.model_class.config_class
        model_type: object = configuration.get("model_type")
        if config_class is None or model_type != config_class.model_type:
            raise ValueError(f"the checkpoint has model_type {model_type!r}, not that of the family {family.value}.")
        return LabelColumns.from_configuration(configuration, settings.dataset_class_set, stuff_class_names)

    @classmethod
    def checked_processor(cls, loader: TransformersLoader, settings: SegmentationModelSettings) -> BaseImageProcessor:
        """
        Load the image processor of a checkpoint, and check that results made from its images cover the whole image.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.
        settings : SegmentationModelSettings
            Settings naming the task.

        Returns
        -------
        BaseImageProcessor
            Image processor.

        Raises
        ------
        ValueError
            If it cuts off edges of images, which the model would never see, or splits images into windows, whose masks
            cannot be joined, for another task than semantic segmentation.
        """
        processor: BaseImageProcessor = loader.load_image_processor()
        if getattr(processor, "do_split_image", False) and settings.task is not SegmentationTask.SEMANTIC:
            raise ValueError(f"a checkpoint that splits images into windows is for semantic, not {settings.task}.")
        if any(cls._is_cropped(processor, width, height) for width, height in cls.CROP_PROBE_IMAGE_SIZES):
            raise ValueError(
                f"the {processor.__class__.__name__} of the checkpoint cuts off edges of images, so results would not "
                + "cover them. Turn its cropping off in the processor configuration of the checkpoint."
            )
        return processor

    @staticmethod
    def _is_cropped(processor: BaseImageProcessor, width: int, height: int) -> bool:
        # An edge is seen if a line along it changes what the processor gives. Settings alone do not tell: some
        # processors crop without a setting that says so, and others ignore the one they have.
        images: list[Image.Image] = [Image.new("RGB", (width, height)) for _ in range(5)]
        lines: list[tuple[int, int, int, int]] = [
            (0, 0, 1, height),
            (width - 1, 0, width, height),
            (0, 0, width, 1),
            (0, height - 1, width, height),
        ]
        for image, line in zip(images[1:], lines, strict=True):
            image.paste((255, 255, 255), line)
        batches: list[PixelBatch] = PixelBatch.group(processor, images, torch.device("cpu"), len(images))
        values: torch.Tensor = torch.cat([batch.pixel_values for batch in batches]).reshape(len(images), -1)
        return not bool((values[1:] != values[:1]).any(dim=1).all())

    def run(self, images: Sequence[Image.Image] | Sequence[torch.Tensor], batch_size: int) -> list[list[RowOutputs]]:
        """
        Run the network on images of any sizes.

        Parameters
        ----------
        images : Sequence[Image.Image] | Sequence[torch.Tensor]
            RGB PIL images, or RGB ``uint8`` tensors of shape (3, H, W).
        batch_size : int
            Most rows of one forward pass.

        Returns
        -------
        list[list[RowOutputs]]
            Outputs for each image, in input order: one row, or one for each window of an image split into windows.
        """
        outputs_of_image: list[list[RowOutputs]] = [[] for _ in images]
        for batch in PixelBatch.group(self.processor, images, self.runtime.tensor_device, batch_size):
            outputs: dict[str, torch.Tensor] = {
                name: values.float()
                for name, values in self.runtime.run_tensors(
                    {SegmentationModule.PIXEL_VALUES: batch.pixel_values}
                ).items()
            }
            for position, row in enumerate(batch.rows):
                outputs_of_image[row.image_index].append(
                    RowOutputs(row, {name: values[position] for name, values in outputs.items()})
                )
        return outputs_of_image

    @classmethod
    def _load_export(
        cls,
        settings: SegmentationModelSettings,
        family: CheckpointFamily,
        model_downloader: ModelDownloader,
        stuff_class_names: Collection[str],
    ) -> Self:
        directory: Path = Path(settings.weights.name)
        exported_models: ExportedSegmentationModels = ExportedSegmentationModels.read(directory)
        if (exported_models.backend, exported_models.family) != (settings.backend, family.value):
            raise ValueError(
                f"{directory} was exported from a {exported_models.family} checkpoint of {exported_models.backend}, "
                + f"not {family.value} of {settings.backend}."
            )
        exported_models.check_runtime(settings.execution.runtime, directory)
        license: LicenseExpression = model_downloader.check_use(
            SEGMENTATION_WEIGHTS, replace(settings.weights, name=exported_models.source_weights)
        )
        loader: TransformersLoader = TransformersLoader(
            model_downloader.hub_settings.pretrained_keywords(settings.weights.name)
        )
        return cls(
            label_columns=cls.checked_label_columns(loader, settings, family, stuff_class_names),
            processor=cls.checked_processor(loader, settings),
            runtime=settings.execution.open_model(directory, exported_models.model),
            license=license,
        )
