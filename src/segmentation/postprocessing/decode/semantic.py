import torch

from ...classes import ClassSet
from ...results.decoded.tensors import SemanticTensors
from ...results.raw import ImagePrediction, MaskPlacement, PixelPrediction, QueryPrediction
from ...settings.post_processing import SemanticPostProcessing
from ...utils import MapSlicer


class SemanticDecoder:
    """
    Gives every pixel of an image its best-scored class, for ``SemanticSegmenter``.

    Class maps are resized to the image a few classes at a time, keeping only the best so far, which gives the class map
    of resizing them all at once.
    """

    @classmethod
    def decode(
        cls, prediction: ImagePrediction, class_set: ClassSet, post_processing: SemanticPostProcessing
    ) -> SemanticTensors:
        """
        Decode the prediction of one image.

        Parameters
        ----------
        prediction : ImagePrediction
            Class maps, or masks with class scores, which are combined into class maps.
        class_set : ClassSet
            Classes of the prediction.
        post_processing : SemanticPostProcessing
            Threshold to apply.

        Returns
        -------
        SemanticTensors
            Class and score of every pixel, on the device of the prediction; no class where the background is best.
        """
        pixels: PixelPrediction = prediction.to_pixels() if isinstance(prediction, QueryPrediction) else prediction
        shape: tuple[int, int] = (pixels.image_size.height, pixels.image_size.width)
        best: torch.Tensor = pixels.class_maps.new_full(shape, -torch.inf)
        log_sum: torch.Tensor = best
        class_map: torch.Tensor = torch.zeros(shape, dtype=torch.int32, device=best.device)
        for classes in MapSlicer.slices(pixels.class_maps.shape[0], pixels.image_size):
            maps: torch.Tensor = MaskPlacement.resize(pixels.class_maps[classes], pixels.image_size)
            values, indices = maps.max(dim=0)
            class_map = torch.where(values > best, indices.to(torch.int32) + classes.start, class_map)
            best = torch.maximum(values, best)
            if pixels.is_softmax_scored:
                log_sum = torch.logaddexp(log_sum, maps.logsumexp(dim=0))
        scores: torch.Tensor = (best - log_sum).exp() if pixels.is_softmax_scored else best
        # Written so that a score that is not a number, as of a model that overflowed, gives no class.
        is_classified: torch.Tensor = (scores >= post_processing.score_threshold) & (class_map < len(class_set))
        return SemanticTensors(
            class_map=class_map.masked_fill(~is_classified, SemanticTensors.NO_CLASS),
            scores=scores,
            class_set=class_set,
        )
