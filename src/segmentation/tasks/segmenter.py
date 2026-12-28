from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched
from typing import ClassVar

import torch
from image_container import HighBitDepth, ImageInput, PILImageContainer
from image_tools import ImageSize
from PIL import Image

from ..backends.model import SegmentationModel
from ..results.raw import ImagePrediction
from .task import SegmentationTask


@dataclass(frozen=True, eq=False)
class Segmenter[OptionsT, TensorsT, ResultT](ABC):
    """
    Segments images with a loaded model: the base of the segmenters of the three tasks.

    A segmenter decodes what the model predicts into the results of its task; the base owns what they share:
    mini-batching, RGB conversion and the choice of the post-processing. ``segment``, ``segment_images`` and
    ``iter_segment_images`` return NumPy results on the host. ``segment_tensors`` takes image tensors and keeps the
    results on the device, for pipelines whose next stage runs on the same GPU; ``iter_segment_tensors`` does so one
    image at a time.

    Attributes
    ----------
    model : SegmentationModel
        Model, which segmenters of several tasks may share.

    Raises
    ------
    KeyError
        If the post-processing of the model settings names a class the model lacks.
    ValueError
        If the model was not trained for the task.
    """

    TASK: ClassVar[SegmentationTask]
    """Task of the segmenter."""

    model: SegmentationModel

    def __post_init__(self) -> None:
        trained_task: SegmentationTask = self.model.settings.task
        if self.TASK not in trained_task.provided_tasks:
            raise ValueError(f"the model was trained for {trained_task} segmentation, not {self.TASK}.")
        self._check(self._default_post_processing())

    @abstractmethod
    def _default_post_processing(self) -> OptionsT:
        """
        Post-processing of the task in the settings of the model.

        Returns
        -------
        OptionsT
            The section of the task.
        """

    def _check(self, post_processing: OptionsT) -> None:
        """
        Reject a post-processing the model cannot run, before any computation; thresholds alone fit every model.

        Parameters
        ----------
        post_processing : OptionsT
            Post-processing of a call.

        Raises
        ------
        KeyError
            If it names a class the model lacks.
        ValueError
            If it names a class the task does not segment.
        """

    @abstractmethod
    def _decode(self, prediction: ImagePrediction, post_processing: OptionsT) -> TensorsT:
        """
        Turn the prediction of one image into its result.

        Parameters
        ----------
        prediction : ImagePrediction
            What the model predicted.
        post_processing : OptionsT
            Post-processing to apply.

        Returns
        -------
        TensorsT
            Result on the device of the prediction.
        """

    @abstractmethod
    def _to_result(self, tensors: TensorsT) -> ResultT:
        """
        Copy a result to the host.

        Parameters
        ----------
        tensors : TensorsT
            Result on the device.

        Returns
        -------
        ResultT
            The same result as NumPy arrays.
        """

    def segment(self, image: ImageInput, post_processing: OptionsT | None = None) -> ResultT:
        """
        Segment a single image.

        Parameters
        ----------
        image : ImageInput
            Input image.
        post_processing : OptionsT | None
            Post-processing of this call; None takes that of the model settings.

        Returns
        -------
        ResultT
            Result at the size of the image.

        Raises
        ------
        KeyError
            If ``post_processing`` names a class the model lacks.
        ValueError
            If the image has a high bit depth or is too elongated for the model, or ``post_processing`` names a
            class the task does not segment.
        """
        return self.segment_images([image], post_processing)[0]

    def segment_images(self, images: Sequence[ImageInput], post_processing: OptionsT | None = None) -> list[ResultT]:
        """
        Segment many images, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images of arbitrary sizes.
        post_processing : OptionsT | None
            Post-processing of this call; None takes that of the model settings.

        Returns
        -------
        list[ResultT]
            Result of each image, in input order.

        Raises
        ------
        KeyError
            If ``post_processing`` names a class the model lacks.
        ValueError
            If an image has a high bit depth or is too elongated for the model, or ``post_processing`` names a
            class the task does not segment; raised before any computation.
        """
        options: OptionsT = self._checked_options(post_processing)
        checked_images: list[ImageInput] = self._checked_images(images)
        return list(self._iter_results(checked_images, options))

    def iter_segment_images(
        self, images: Iterable[ImageInput], post_processing: OptionsT | None = None
    ) -> Iterator[ResultT]:
        """
        Segment a stream of images, e.g. video frames, yielding the result of each image.

        Results at the size of the image are large, so only those of one image are held on the host at a time.

        Parameters
        ----------
        images : Iterable[ImageInput]
            Input images of arbitrary sizes; consumed ``settings.execution.batch_size`` at a time.
        post_processing : OptionsT | None
            Post-processing of this call; None takes that of the model settings.

        Returns
        -------
        Iterator[ResultT]
            One result per image, in input order.

        Raises
        ------
        KeyError
            If ``post_processing`` names a class the model lacks; raised at the call.
        ValueError
            If ``post_processing`` names a class the task does not segment; raised at the call. Images
            of a high bit depth or too elongated for the model raise it while iterating.
        """
        options: OptionsT = self._checked_options(post_processing)
        return self._iter_results(images, options)

    def segment_tensors(
        self, images: torch.Tensor | Sequence[torch.Tensor], post_processing: OptionsT | None = None
    ) -> list[TensorsT]:
        """
        Segment image tensors, keeping images and results on the device, e.g. video frames decoded on the GPU.

        Images are prepared on ``model.device``, so no pixel goes through the host unless that is the CPU. The results
        equal those of ``segment_images`` on the same pixels; ``to_result`` copies one to the host.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            RGB ``uint8`` images: one tensor of shape (B, 3, H, W), or a sequence of tensors of shape (3, H, W) and
            arbitrary sizes, all on one device.
        post_processing : OptionsT | None
            Post-processing of this call; None takes that of the model settings.

        Returns
        -------
        list[TensorsT]
            Result of each image, in input order, on ``model.device``.

        Raises
        ------
        KeyError
            If ``post_processing`` names a class the model lacks.
        ValueError
            If an image is not a ``uint8`` tensor of shape (3, H, W) on the device of the others or is too elongated
            for the model, or ``post_processing`` names a class the task does not segment; raised before any
            computation.
        """
        return list(self.iter_segment_tensors(images, post_processing))

    def iter_segment_tensors(
        self, images: torch.Tensor | Sequence[torch.Tensor], post_processing: OptionsT | None = None
    ) -> Iterator[TensorsT]:
        """
        Segment image tensors like ``segment_tensors``, yielding the result of each image.

        Results at the size of the image are large; here the device holds only those the caller keeps.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            RGB ``uint8`` images as ``segment_tensors`` takes them.
        post_processing : OptionsT | None
            Post-processing of this call; None takes that of the model settings.

        Returns
        -------
        Iterator[TensorsT]
            One result per image, in input order, on ``model.device``.

        Raises
        ------
        KeyError
            If ``post_processing`` names a class the model lacks; raised at the call.
        ValueError
            If an image is not a ``uint8`` tensor of shape (3, H, W) on the device of the others or is too elongated
            for the model, or ``post_processing`` names a class the task does not segment; raised at the call.
        """
        tensors: list[torch.Tensor] = self._checked_tensors(images)
        options: OptionsT = self._checked_options(post_processing)
        image_sizes: list[ImageSize] = [ImageSize(width=tensor.shape[2], height=tensor.shape[1]) for tensor in tensors]
        for image_size in set(image_sizes):
            self.model.check_image_size(image_size)
        batch_size: int = self.model.settings.execution.batch_size
        return (
            self._decode(prediction, options)
            for mini_batch, mini_batch_sizes in zip(
                batched(tensors, batch_size), batched(image_sizes, batch_size), strict=True
            )
            for prediction in self.model.predict(mini_batch, mini_batch_sizes)
        )

    def _checked_options(self, post_processing: OptionsT | None) -> OptionsT:
        if post_processing is None:
            return self._default_post_processing()
        self._check(post_processing)
        return post_processing

    def _iter_results(self, images: Iterable[ImageInput], post_processing: OptionsT) -> Iterator[ResultT]:
        # Images are converted as they are read, since a stream may reuse the array of a frame for the next one.
        converted: Iterator[Image.Image] = (
            PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.RAISE).value for image in images
        )
        for rgb_images in batched(converted, self.model.settings.execution.batch_size):
            image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in rgb_images]
            for prediction in self.model.predict(rgb_images, image_sizes):
                yield self._to_result(self._decode(prediction, post_processing))

    def _checked_images(self, images: Iterable[ImageInput]) -> list[ImageInput]:
        image_list: list[ImageInput] = list(images)
        for image in image_list:
            if isinstance(image, Image.Image):
                HighBitDepth.RAISE.to_8_bit(image)
        for image_size in {ImageSize(width=image.width, height=image.height) for image in image_list}:
            self.model.check_image_size(image_size)
        return image_list

    @staticmethod
    def _checked_tensors(images: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if isinstance(images, torch.Tensor) and images.ndim != 4:
            raise ValueError(f"a batch tensor must have shape (B, 3, H, W). got {tuple(images.shape)}")
        tensors: list[torch.Tensor] = list(images)
        for tensor in tensors:
            if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.shape[1] == 0 or tensor.shape[2] == 0:
                raise ValueError(f"images must have shape (3, H, W) with H, W > 0. got {tuple(tensor.shape)}")
            if tensor.dtype != torch.uint8:
                raise ValueError(f"images must be uint8 RGB. got {tensor.dtype}")
            if tensor.device != tensors[0].device:
                raise ValueError(f"images must share one device. got {tensors[0].device} and {tensor.device}")
        return tensors
