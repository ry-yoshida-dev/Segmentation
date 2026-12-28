from dataclasses import dataclass

from image_tools import ImageSize


@dataclass(frozen=True, kw_only=True)
class InputRow:
    """
    What one row of a model input shows: a whole image, or a window of it.

    Attributes
    ----------
    image_index : int
        Position of the image in the mini-batch.
    input_size : ImageSize
        Size of the row.
    content_size : ImageSize
        Size of the resized image: the part of the row that is not padding, from the top left corner, or for a window
        the whole image it was cut from.
    window_start : int | None
        First pixel of the window along the longer side of the resized image; None for a whole image.
    """

    image_index: int
    input_size: ImageSize
    content_size: ImageSize
    window_start: int | None = None
