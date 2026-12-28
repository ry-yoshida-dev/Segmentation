from typing import ClassVar

from image_tools import ImageSize


class MapSlicer:
    """
    Splits work on many maps into slices, so that memory stays bounded however large the image is.

    150 class maps of a 4K image are 5 GB of ``float32``; the slices keep what is resized at once under
    ``MAXIMUM_VALUES``.
    """

    MAXIMUM_VALUES: ClassVar[int] = 2**26
    """Most values resized at once: 256 MB of ``float32``."""

    @classmethod
    def slices(cls, map_count: int, size: ImageSize) -> list[slice]:
        """
        Slice maps so that each slice, resized, stays within ``MAXIMUM_VALUES``.

        Parameters
        ----------
        map_count : int
            Number of maps.
        size : ImageSize
            Size the maps are resized to.

        Returns
        -------
        list[slice]
            Consecutive slices covering every map, each with at least one map.
        """
        step: int = max(1, cls.MAXIMUM_VALUES // (size.width * size.height))
        return [slice(start, start + step) for start in range(0, map_count, step)]
