from .mask_placement import MaskPlacement
from .pixel import PixelPrediction
from .query import QueryPrediction

type ImagePrediction = PixelPrediction | QueryPrediction
"""What a model of any backend predicts for one image, which the decoders of ``postprocessing`` read."""

__all__ = ["ImagePrediction", "MaskPlacement", "PixelPrediction", "QueryPrediction"]
