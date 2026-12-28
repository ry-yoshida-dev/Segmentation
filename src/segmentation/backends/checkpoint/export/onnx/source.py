from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, cast, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import PreTrainedModel
from transformers.image_processing_utils import BaseImageProcessor

from .....settings.model import SegmentationModelSettings
from ....backend import SegmentationBackend
from ....weights import SEGMENTATION_WEIGHTS
from ...checkpoint import SegmentationCheckpoint
from ...family import CheckpointFamily
from ...module import SegmentationModule
from ...pixel_batch import PixelBatch
from ..models import ExportedSegmentationModels


@dataclass(frozen=True, kw_only=True, eq=False)
class CheckpointOnnxSource(OnnxCheckpointSource[ExportedSegmentationModels]):
    """
    What ``SegmentationExporter`` exports of a checkpoint: one model, its configuration and its image processor.

    The model is ``SegmentationModule``, the module PyTorch runs, traced on blank images the checkpoint's processor
    prepares, so its input size is fixed and its batch size is not.

    Attributes
    ----------
    backend : SegmentationBackend
        Backend of the checkpoint.
    family : CheckpointFamily
        Family of the checkpoint.
    source_weights : str
        ``weights.name`` of the settings that name the checkpoint.
    processor : BaseImageProcessor
        Image processor of the checkpoint.
    model : PreTrainedModel
        Model of the checkpoint.
    """

    PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((96, 64), (64, 96))
    BATCH_SIZE: ClassVar[int] = 2
    MODEL_ROLE: ClassVar[str] = "model"

    backend: SegmentationBackend
    family: CheckpointFamily
    source_weights: str
    processor: BaseImageProcessor
    model: PreTrainedModel

    @classmethod
    def load(
        cls,
        settings: SegmentationModelSettings,
        family: CheckpointFamily,
        model_downloader: ModelDownloader,
        stuff_class_names: Collection[str] = (),
    ) -> CheckpointOnnxSource:
        """
        Load the checkpoint ``settings.weights`` names.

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
        CheckpointOnnxSource
            Loaded checkpoint.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the family has no models for the task, or the checkpoint belongs to another family,
            does not have the classes of the settings or crops images, so that the export could not be loaded either.
        """
        SegmentationCheckpoint.check_task(settings, family)
        location: TransformersLocation = model_downloader.locate(SEGMENTATION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        SegmentationCheckpoint.checked_label_columns(loader, settings, family, stuff_class_names)
        return cls(
            backend=settings.backend,
            family=family,
            source_weights=settings.weights.name,
            processor=SegmentationCheckpoint.checked_processor(loader, settings),
            model=cls._traceable(loader.load_model(family.model_class)),
        )

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Give the model, with the batch as its only dynamic axis.

        Returns
        -------
        dict[str, OnnxModelSource]
            The model, under ``MODEL_ROLE``.

        Raises
        ------
        ValueError
            If the image processor gives images of different shapes different sizes.
        """
        probes: list[torch.Tensor] = [
            PixelBatch.group(
                self.processor, [Image.new("RGB", size)] * self.BATCH_SIZE, torch.device("cpu"), self.BATCH_SIZE
            )[0].pixel_values
            for size in self.PROBE_IMAGE_SIZES
        ]
        if len({tuple(probe.shape) for probe in probes}) != 1:
            raise ValueError("only checkpoints whose image processor gives every image one size can be exported.")
        return {
            self.MODEL_ROLE: OnnxModelSource(
                module=SegmentationModule(self.model.float().cpu(), self.family.output_names),
                example_inputs={SegmentationModule.PIXEL_VALUES: probes[0]},
                output_names=self.family.output_names,
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the configuration and the image processor, which loading the export reads.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model, by role.
        """
        self.model.config.save_pretrained(directory)
        self.processor.save_pretrained(directory)

    @override
    def exported_models(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ExportedSegmentationModels:
        """
        Record the family and the weights.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model, by role.

        Returns
        -------
        ExportedSegmentationModels
            Exported models.
        """
        return ExportedSegmentationModels(
            backend=self.backend,
            family=self.family.value,
            source_weights=self.source_weights,
            runtime=runtime,
            model=model_names[self.MODEL_ROLE],
        )

    @staticmethod
    def _traceable(model: PreTrainedModel) -> PreTrainedModel:
        # The fused attention of PyTorch fixes the batch size of Swin backbones when it is decomposed for ONNX.
        model.set_attn_implementation("eager")
        probabilities: object = getattr(model, "attn_mask_probs", None)
        if isinstance(probabilities, torch.Tensor):
            # EoMT chooses its path by these training-time probabilities, which tracing cannot do by a tensor.
            values: list[float] = cast(list[float], probabilities.tolist())
            if any(0.0 < value < 1.0 for value in values):
                raise ValueError(f"the checkpoint masks attention at random, with the probabilities {values}.")
            del model.attn_mask_probs
            setattr(model, "attn_mask_probs", values)
        return model
