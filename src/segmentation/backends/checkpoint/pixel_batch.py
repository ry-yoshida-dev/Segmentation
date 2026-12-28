from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from image_tools import ImageSize
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor
from transformers.image_transforms import (
    get_size_with_aspect_ratio,  # pyright: ignore[reportUnknownVariableType]
)
from transformers.image_utils import ImageInput

from .input_row import InputRow
from .module import SegmentationModule


@dataclass(frozen=True, eq=False)
class PixelBatch:
    """
    Images, or windows of images, that a checkpoint's processor brought to one size, which run in one forward pass.

    Images are grouped by size, so none is padded to another's size, which would change results with the batch.

    Attributes
    ----------
    rows : tuple[InputRow, ...]
        What each row shows.
    pixel_values : torch.Tensor
        Processed images, shape (len(rows), 3, H, W).

    Raises
    ------
    ValueError
        If ``pixel_values`` does not hold one image per row.
    """

    MAXIMUM_WINDOWS: ClassVar[int] = 32
    """
    Most windows of one image. Its class maps are joined at the size of the resized image: 32 windows of 512 pixels with
    150 classes take 5 GB, and an image a few pixels high would take hundreds.
    """

    rows: tuple[InputRow, ...]
    pixel_values: torch.Tensor

    def __post_init__(self) -> None:
        if self.pixel_values.ndim != 4 or self.pixel_values.shape[0] != len(self.rows):
            shape: tuple[int, ...] = tuple(self.pixel_values.shape)
            raise ValueError(f"pixel_values must have shape ({len(self.rows)}, 3, H, W). got {shape}")

    @classmethod
    def group(
        cls,
        processor: BaseImageProcessor,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        device: torch.device,
        batch_size: int,
    ) -> list["PixelBatch"]:
        """
        Process images and group them by processed size.

        Images of one input size are processed in one call, since equal inputs give equal outputs without padding.

        Parameters
        ----------
        processor : BaseImageProcessor
            Image processor of the checkpoint.
        images : Sequence[Image.Image] | Sequence[torch.Tensor]
            RGB PIL images, or ``uint8`` tensors of shape (3, H, W).
        device : torch.device
            Device to process on, the one of the model.
        batch_size : int
            Most rows of a batch; an image split into windows has several.

        Returns
        -------
        list[PixelBatch]
            Batches holding every row once, those of one image in order.

        Raises
        ------
        ValueError
            If ``check_image_size`` rejects an image.
        """
        by_image_size: defaultdict[ImageSize, list[int]] = defaultdict(list)
        mixed_images: list[Image.Image | torch.Tensor] = list(images)
        for index, image in enumerate(mixed_images):
            size: ImageSize = (
                ImageSize.from_image(image)
                if isinstance(image, Image.Image)
                else ImageSize(width=image.shape[2], height=image.shape[1])
            )
            by_image_size[size].append(index)
        by_input_size: defaultdict[ImageSize, list[PixelBatch]] = defaultdict(list)
        for image_size, indices in by_image_size.items():
            processed: PixelBatch = cls._process(processor, images, indices, image_size, device)
            by_input_size[processed.rows[0].input_size].append(processed)
        batches: list[PixelBatch] = []
        for parts in by_input_size.values():
            rows: tuple[InputRow, ...] = tuple(row for part in parts for row in part.rows)
            pixel_values: torch.Tensor = (
                parts[0].pixel_values if len(parts) == 1 else torch.cat([part.pixel_values for part in parts])
            )
            batches.extend(
                cls(rows[start : start + batch_size], pixel_values[start : start + batch_size])
                for start in range(0, len(rows), batch_size)
            )
        return batches

    @classmethod
    def _process(
        cls,
        processor: BaseImageProcessor,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        indices: list[int],
        image_size: ImageSize,
        device: torch.device,
    ) -> "PixelBatch":
        cls.check_image_size(processor, image_size)
        features: Mapping[str, object] = processor(
            images=cast(ImageInput, [images[index] for index in indices]), return_tensors="pt", device=device
        )
        pixel_values: torch.Tensor = cast(torch.Tensor, features[SegmentationModule.PIXEL_VALUES])
        input_size: ImageSize = ImageSize(width=pixel_values.shape[3], height=pixel_values.shape[2])
        windows: list[list[int]] = [
            offsets.tolist() for offsets in cast(Sequence[torch.Tensor], features.get("patch_offsets", ()))
        ]
        if not windows:
            content_size: ImageSize = cls._content_size(processor, features, image_size, input_size)
            return cls(
                tuple(
                    InputRow(image_index=index, input_size=input_size, content_size=content_size) for index in indices
                ),
                pixel_values,
            )
        # The last window ends where the resized image does, on its longer side.
        longer_side: int = max(end for _, _, end in windows)
        split_size: ImageSize = (
            ImageSize(width=input_size.width, height=longer_side)
            if image_size.height > image_size.width
            else ImageSize(width=longer_side, height=input_size.height)
        )
        return cls(
            tuple(
                InputRow(
                    image_index=indices[position],
                    input_size=input_size,
                    content_size=split_size,
                    window_start=start,
                )
                for position, start, _ in windows
            ),
            pixel_values,
        )

    @classmethod
    def check_image_size(cls, processor: BaseImageProcessor, image_size: ImageSize) -> None:
        """
        Reject an image too elongated for a processor.

        Parameters
        ----------
        processor : BaseImageProcessor
            Image processor of the checkpoint.
        image_size : ImageSize
            Size of the image.

        Raises
        ------
        ValueError
            If the shorter side of the image would vanish at the size of the input, or the image would be split into
            more than ``MAXIMUM_WINDOWS`` windows.
        """
        options: Mapping[str, object] = processor.to_dict()
        longer_side: int = max(image_size.width, image_size.height)
        shorter_side: int = min(image_size.width, image_size.height)
        if options.get("do_split_image") is True and longer_side > cls.MAXIMUM_WINDOWS * shorter_side:
            raise ValueError(
                f"an image of {image_size.width}x{image_size.height} is too elongated for the model, which runs "
                + f"windows along the longer side: at most {cls.MAXIMUM_WINDOWS} times the shorter one."
            )
        size: Mapping[str, int | None] = cast(Mapping[str, int | None], options.get("size") or {})
        shortest_edge: int | None = size.get("shortest_edge")
        longest_edge: int | None = size.get("longest_edge")
        if shortest_edge is None or longest_edge is None:
            return
        shape: tuple[int, int] = get_size_with_aspect_ratio(
            (image_size.height, image_size.width), shortest_edge, longest_edge
        )
        if min(shape) < 1:
            raise ValueError(
                f"an image of {image_size.width}x{image_size.height} is too elongated for the model: with a longer "
                + f"side of at most {longest_edge}, its shorter side would vanish."
            )

    @staticmethod
    def _content_size(
        processor: BaseImageProcessor, features: Mapping[str, object], image_size: ImageSize, input_size: ImageSize
    ) -> ImageSize:
        pixel_mask: object = features.get("pixel_mask")
        if isinstance(pixel_mask, torch.Tensor):
            # Images of one size have equal padding.
            is_content: torch.Tensor = pixel_mask[0] > 0
            return ImageSize(width=int(is_content.any(dim=0).sum()), height=int(is_content.any(dim=1).sum()))
        options: Mapping[str, object] = processor.to_dict()
        if "patch_offsets" not in features or options.get("do_pad") is not True:
            return input_size
        # The processor of EoMT pads without saying how much; this is how its own post-processing finds out.
        size: Mapping[str, int] = cast(Mapping[str, int], options["size"])
        height, width = get_size_with_aspect_ratio(
            (image_size.height, image_size.width), size["shortest_edge"], size["longest_edge"]
        )
        return ImageSize(width=width, height=height)
