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
    def slices(cls, map_count: int, *sizes: ImageSize) -> list[slice]:
        """
        Slice maps so that each slice, resized, stays within ``MAXIMUM_VALUES``.

        Parameters
        ----------
        map_count : int
            Number of maps.
        *sizes : ImageSize
            Every size the maps are resized to, one after the other; at least one.

        Returns
        -------
        list[slice]
            Consecutive slices covering every map, each with at least one map.
        """
        largest: int = max(size.width * size.height for size in sizes)
        step: int = max(1, cls.MAXIMUM_VALUES // largest)
        return [slice(start, start + step) for start in range(0, map_count, step)]
