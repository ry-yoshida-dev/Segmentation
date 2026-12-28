from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import torch
from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import PreTrainedConfig
from transformers.image_processing_utils import BaseImageProcessor

from ...settings.model import SegmentationModelSettings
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
            was made for another runtime, the labels do not match ``dataset_class_set``, or a license or a revision is
            given for a catalog checkpoint or its export.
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
            processor=loader.load_image_processor(),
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
            processor=loader.load_image_processor(),
            runtime=settings.execution.open_model(directory, exported_models.model),
            license=license,
        )
