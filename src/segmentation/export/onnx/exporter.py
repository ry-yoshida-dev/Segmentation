from pathlib import Path

from dataclass_initializer import DataclassInitializer
from inference_engine import ExportedModels, OnnxExportSettings
from model_downloader import ModelDownloader

from ...backends import SegmentationBackend
from ...backends.checkpoint.export.onnx import CheckpointOnnxSource
from ...backends.mask_classification import MaskClassificationParameters
from ...backends.pixel_classification import PixelClassificationParameters
from ...settings.model import SegmentationModelSettings


class SegmentationExporter:
    """
    Exports a checkpoint to ONNX, for ONNX Runtime or a Triton server.

    The settings then name the export directory as ``weights.name``, with ``runtime`` ``ONNX`` or ``TRITON``.
    """

    def export(
        self,
        settings: SegmentationModelSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedModels:
        """
        Export the checkpoint of ``settings``.

        Parameters
        ----------
        settings : SegmentationModelSettings
            Backend and weights; ``device`` and ``precision`` are ignored, exported models are float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``ExportedModels.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.execution.runtime`` is not ``PYTORCH``, the checkpoint contradicts the settings, its image
            processor gives images of different shapes inputs of different sizes, or the Triton model name is not a
            valid directory name.
        """
        settings.execution.check_exportable()
        source: CheckpointOnnxSource = self._source(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)

    @staticmethod
    def _source(settings: SegmentationModelSettings, model_downloader: ModelDownloader) -> CheckpointOnnxSource:
        match settings.backend:
            case SegmentationBackend.MASK_CLASSIFICATION:
                masks: MaskClassificationParameters = DataclassInitializer.build(
                    MaskClassificationParameters, settings.parameters
                )
                return CheckpointOnnxSource.load(settings, masks.family, model_downloader, masks.stuff_class_names)
            case SegmentationBackend.PIXEL_CLASSIFICATION:
                pixels: PixelClassificationParameters = DataclassInitializer.build(
                    PixelClassificationParameters, settings.parameters
                )
                return CheckpointOnnxSource.load(settings, pixels.family, model_downloader)
