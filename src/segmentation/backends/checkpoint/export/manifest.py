from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ... import SegmentationBackend


@dataclass(frozen=True, kw_only=True)
class SegmentationExportManifest(ExportManifest):
    """
    What ``SegmentationExporter`` records next to an exported model, from which it is loaded again.

    Attributes
    ----------
    backend : SegmentationBackend
        Backend that runs the model.
    family : str
        Family of the exported checkpoint, a value of the family enum of the backend.
    source_weights : str
        ``weights.name`` of the settings the model was exported from: a catalog name, Hub repository or local directory,
        whose license is that of the export.
    runtime : RuntimeKind
        ``ONNX`` when the model is a file of the directory, ``TRITON`` when it is served by Triton.
    model : str
        The model: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the model name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "segmentation_export.json"
    EXPORT_KIND: ClassVar[str] = "segmentation model"

    backend: SegmentationBackend
    family: str
    source_weights: str
    model: str

    @override
    def recorded_models(self) -> dict[str, str]:
        """
        Name of the model of the export.

        Returns
        -------
        dict[str, str]
            ``model``, under the role of the same name.
        """
        return {"model": self.model}
