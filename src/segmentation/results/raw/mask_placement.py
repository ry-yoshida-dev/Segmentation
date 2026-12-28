from dataclasses import dataclass

import torch
from image_tools import ImageSize

from ...utils import MapSlicer


@dataclass(frozen=True, kw_only=True)
class MaskPlacement:
    """
    Where the maps a model predicts for one image lie in it: how ``QueryPrediction`` brings masks to the image.

    A model predicts maps smaller than its input, and its input may hold the resized image with padding on the right and
    at the bottom. Maps are resized to the input, cut to the resized image and resized to the original image, as the
    authors of EoMT and Mask2Former do; every resizing is bilinear.

    Attributes
    ----------
    image_size : ImageSize
        Size of the original image.
    input_size : ImageSize | None
        Size of the model input the maps are resized to first; None resizes them to the image directly, for models whose
        reference post-processing does so and whose input has no padding.
    content_size : ImageSize | None
        Size of the resized image within the input; None when it fills the input.

    Raises
    ------
    ValueError
        If ``content_size`` is given without ``input_size`` or exceeds it.
    """

    image_size: ImageSize
    input_size: ImageSize | None = None
    content_size: ImageSize | None = None

    def __post_init__(self) -> None:
        if self.content_size is None:
            return
        if (
            self.input_size is None
            or self.content_size.width > self.input_size.width
            or self.content_size.height > self.input_size.height
        ):
            raise ValueError(f"content_size {self.content_size} must lie within input_size {self.input_size}.")

    def to_content(self, maps: torch.Tensor) -> torch.Tensor:
        """
        Bring maps to the resolution of the resized image, without padding.

        Parameters
        ----------
        maps : torch.Tensor
            Predicted maps, shape (N, h, w).

        Returns
        -------
        torch.Tensor
            Maps, shape (N, H', W'); ``maps`` itself without ``input_size``.
        """
        if self.input_size is None:
            return maps
        resized: torch.Tensor = self.resize(maps, self.input_size)
        if self.content_size is None:
            return resized
        return resized[:, : self.content_size.height, : self.content_size.width]

    def to_image(self, maps: torch.Tensor) -> torch.Tensor:
        """
        Bring maps to the resolution of the original image.

        Parameters
        ----------
        maps : torch.Tensor
            Predicted maps, shape (N, h, w).

        Returns
        -------
        torch.Tensor
            Maps, shape (N, H, W).
        """
        return self.resize(self.to_content(maps), self.image_size)

    def slices(self, map_count: int) -> list[slice]:
        """
        Slice maps so that ``to_image`` of a slice has bounded memory, also when the input is larger than the image.

        Parameters
        ----------
        map_count : int
            Number of maps.

        Returns
        -------
        list[slice]
            Consecutive slices covering every map.
        """
        if self.input_size is None:
            return MapSlicer.slices(map_count, self.image_size)
        return MapSlicer.slices(map_count, self.input_size, self.image_size)

    @staticmethod
    def resize(maps: torch.Tensor, size: ImageSize) -> torch.Tensor:
        """
        Resize maps bilinearly.

        Parameters
        ----------
        maps : torch.Tensor
            Maps, shape (N, h, w).
        size : ImageSize
            Size to resize to.

        Returns
        -------
        torch.Tensor
            Maps, shape (N, size.height, size.width).
        """
        return torch.nn.functional.interpolate(
            maps[None], size=(size.height, size.width), mode="bilinear", align_corners=False
        )[0]
