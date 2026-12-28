from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from image_tools import ImageSize
from license_kit import LicenseExpression
from PIL import Image

from ..classes import ClassSet
from ..results.raw import ImagePrediction
from ..settings.model import SegmentationModelSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class SegmentationModel(ABC):
    """
    A loaded model, which the segmenters of ``tasks`` run, whatever its backend.

    The model of each backend implements ``predict``: preparing the images and running the network. What it returns is
    not yet a segmentation; a segmenter decodes it for its task, so one model serves several segmenters.

    Attributes
    ----------
    settings : SegmentationModelSettings
        Settings the model was loaded with.
    class_set : ClassSet
        Classes of every result: those of the dataset the settings name, else the model's own.
    license : LicenseExpression
        License of the weights with the terms of their training datasets, for an export those of the weights it was made
        from; ``license_kit.UseAssessment.of`` gives what a use of them requires.
    """

    settings: SegmentationModelSettings
    class_set: ClassSet
    license: LicenseExpression

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """
        Device the images are prepared on, and the predictions are left on.

        Returns
        -------
        torch.device
            Device of the model, or the CPU when what runs the model takes images from the host only.
        """

    def check_image_size(self, image_size: ImageSize) -> None:
        """
        Reject an image ``predict`` could not prepare, before anything is computed; a model without limits takes all.

        Parameters
        ----------
        image_size : ImageSize
            Size of an image.

        Raises
        ------
        ValueError
            If the image is so elongated that its shorter side would vanish at the size of the input, or that it would
            be split into too many windows.
        """

    @abstractmethod
    def predict(
        self, images: Sequence[Image.Image] | Sequence[torch.Tensor], image_sizes: Sequence[ImageSize]
    ) -> Iterable[ImagePrediction]:
        """
        Run the network on images, at most ``settings.execution.batch_size`` inputs at a time.

        Parameters
        ----------
        images : Sequence[Image.Image] | Sequence[torch.Tensor]
            RGB PIL images, or RGB ``uint8`` tensors of shape (3, H, W) on one device, of arbitrary sizes.
        image_sizes : Sequence[ImageSize]
            Size of each image.

        Returns
        -------
        Iterable[ImagePrediction]
            Prediction of each image, in input order, on ``device``; to be read once, since the models prepare the
            predictions of large images one after the other.
        """
