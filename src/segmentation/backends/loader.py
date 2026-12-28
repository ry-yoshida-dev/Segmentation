from model_downloader import ModelDownloader

from ..settings.model import SegmentationModelSettings
from .model import SegmentationModel


class SegmentationModelLoader:
    """
    Loads the model of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: SegmentationModelSettings, model_downloader: ModelDownloader | None = None) -> SegmentationModel:
        """
        Load a model.

        The settings are checked against their backend first, then the intended use, both before anything is
        downloaded. The use is checked against the licensing of the weights: their license combined with the terms of
        their training datasets for catalog weights, ``weights.license`` or else ``license_kit.UNDECLARED_LICENSE`` for
        any other. For an export, the use is checked for the weights it was made from.

        Parameters
        ----------
        settings : SegmentationModelSettings
            Backend, weights, task, classes and how the model runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        SegmentationModel
            Loaded model, with the license of its weights.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown, missing or invalid, the family has no models for the task, a license or a
            revision is given for catalog weights, which declare their own, the weights belong to another family, their
            classes do not match ``dataset_class_set``, or an export was made for another runtime.
        OSError
            If the weights cannot be found.
        """
        return settings.backend.model_class.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
