from typing import cast

import torch
from array_type import BoolArray

from ...classes import ClassSet
from ...classes.thing_finder import ThingClassFinder
from ...results.decoded.tensors import PanopticTensors
from ...results.raw import QueryPrediction
from ...settings.post_processing import PanopticPostProcessing


class PanopticDecoder:
    """
    Turns masks with class scores into segments that do not overlap, for ``PanopticSegmenter``.

    Each pixel goes to the mask with the highest class score times mask probability; masks that keep too little of their
    pixels are dropped, and the masks of one stuff class are joined. This is the post-processing of MaskFormer, which
    EoMT and Mask2Former use, computed for all masks at once instead of one after the other.
    """

    @classmethod
    def decode(
        cls, prediction: QueryPrediction, class_set: ClassSet, post_processing: PanopticPostProcessing
    ) -> PanopticTensors:
        """
        Decode the prediction of one image.

        Parameters
        ----------
        prediction : QueryPrediction
            Masks and class scores of the image.
        class_set : ClassSet
            Classes of the prediction.
        post_processing : PanopticPostProcessing
            Thresholds to apply.

        Returns
        -------
        PanopticTensors
            Segment of every pixel and the class of every segment, on the device of the prediction.
        """
        scores, class_indices = prediction.class_scores.max(dim=1)
        is_candidate: torch.Tensor = (
            (class_indices < len(class_set))
            & (scores >= prediction.no_object_scores)
            & (scores >= post_processing.confidence_threshold)
        )
        queries: torch.Tensor = torch.nonzero(is_candidate)[:, 0]
        if queries.shape[0] == 0:
            return PanopticTensors.empty(prediction.image_size, class_set, scores.device)
        scores, class_indices = scores[queries], class_indices[queries]
        winners, winner_probabilities, own_areas = cls._winners(
            prediction, queries, scores, post_processing.mask_threshold
        )
        count: int = queries.shape[0]
        is_inside: torch.Tensor = winner_probabilities >= post_processing.mask_threshold
        won_areas: torch.Tensor = torch.bincount(winners.flatten(), minlength=count)
        kept_areas: torch.Tensor = torch.bincount(winners[is_inside], minlength=count)
        is_segment: torch.Tensor = (kept_areas > 0) & (won_areas >= own_areas * post_processing.overlap_threshold)
        segment_of_query, segments = cls._segments(is_segment, class_indices, class_set)
        lookup: torch.Tensor = torch.tensor(segment_of_query, dtype=torch.int32, device=scores.device)
        segment_map: torch.Tensor = lookup[winners].masked_fill(~is_inside, PanopticTensors.NO_SEGMENT)
        first_queries: torch.Tensor = torch.tensor(segments, dtype=torch.int64, device=scores.device)
        return PanopticTensors(
            segment_map=segment_map,
            confidences=scores[first_queries],
            class_indices=class_indices[first_queries],
            class_set=class_set,
        )

    @staticmethod
    def _winners(
        prediction: QueryPrediction, queries: torch.Tensor, scores: torch.Tensor, mask_threshold: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape: tuple[int, int] = (prediction.image_size.height, prediction.image_size.width)
        best: torch.Tensor = scores.new_full(shape, -torch.inf)
        winner_probabilities: torch.Tensor = scores.new_zeros(shape)
        winners: torch.Tensor = torch.zeros(shape, dtype=torch.int64, device=scores.device)
        areas: list[torch.Tensor] = []
        for part in prediction.placement.slices(queries.shape[0]):
            probabilities: torch.Tensor = prediction.placement.to_image(prediction.mask_logits[queries[part]]).sigmoid()
            areas.append((probabilities >= mask_threshold).sum(dim=(1, 2)))
            values, indices = (probabilities * scores[part, None, None]).max(dim=0)
            is_better: torch.Tensor = values > best
            best = torch.maximum(values, best)
            winners = torch.where(is_better, indices + part.start, winners)
            winner_probabilities = torch.where(
                is_better, probabilities.gather(0, indices[None])[0], winner_probabilities
            )
        return winners, winner_probabilities, torch.cat(areas)

    @staticmethod
    def _segments(
        is_segment: torch.Tensor, class_indices: torch.Tensor, class_set: ClassSet
    ) -> tuple[list[int], list[int]]:
        # The number of segments decides the shape of the result, so the host waits for the device once here.
        columns: list[list[int]] = cast(
            list[list[int]], torch.stack([is_segment.to(class_indices.dtype), class_indices]).tolist()
        )
        kept, classes = columns
        is_thing: BoolArray = ThingClassFinder.mask_of(class_set)
        segment_of_query: list[int] = []
        segment_of_stuff: dict[int, int] = {}
        first_queries: list[int] = []
        for query, (is_kept, class_index) in enumerate(zip(kept, classes, strict=True)):
            if not is_kept:
                segment_of_query.append(PanopticTensors.NO_SEGMENT)
            elif class_index in segment_of_stuff:
                segment_of_query.append(segment_of_stuff[class_index])
            else:
                segment_of_query.append(len(first_queries))
                if not is_thing[class_index]:
                    segment_of_stuff[class_index] = len(first_queries)
                first_queries.append(query)
        return segment_of_query, first_queries
