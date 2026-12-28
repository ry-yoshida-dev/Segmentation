import numpy as np
from array_type import BoolArray, Int64Array


class RunLengthEncoder:
    """
    Writes a mask as the uncompressed run-length encoding of COCO, which ``pycocotools`` reads.
    """

    @staticmethod
    def encode(mask: BoolArray) -> dict[str, list[int]]:
        """
        Encode a mask.

        Parameters
        ----------
        mask : BoolArray
            Mask, shape (H, W).

        Returns
        -------
        dict[str, list[int]]
            ``size``, the height and width, and ``counts``, the lengths of the runs of pixels outside and inside the
            mask in turn, column by column, the first being outside.
        """
        pixels: BoolArray = mask.ravel(order="F")
        starts: Int64Array = (np.flatnonzero(pixels[1:] != pixels[:-1]) + 1).astype(np.int64)
        counts: list[int] = np.diff(starts, prepend=0, append=len(pixels)).tolist()
        return {"size": list(mask.shape), "counts": [0, *counts] if pixels[0] else counts}
