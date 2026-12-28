import numpy as np
import torch
from array_type import BoolArray

from ...classes import ClassSet
from ...classes.thing_finder import ThingClassFinder
from ...results.decoded.tensors import InstanceTensors
from ...results.raw import QueryPrediction
from ...settings.post_processing import InstancePostProcessing
from ...utils import MapSlicer


class InstanceDecoder:
    """
    Turns masks with class scores into instances, for ``InstanceSegmenter``.

    Every (mask, class) pair above the threshold is an instance, as in the evaluation of Mask2Former, EoMT and RF-DETR,
    so one mask may be reported with two classes. Masks may overlap. Only masks that can pass the threshold are resized
    to the image.
    """

    @classmethod
    def decode(
        cls, prediction: QueryPrediction, class_set: ClassSet, post_processing: InstancePostProcessing
    ) -> InstanceTensors:
        """
        Decode the prediction of one image.

        Parameters
        ----------
        prediction : QueryPrediction
            Masks and class scores of the image.
        class_set : ClassSet
            Classes of the prediction.
        post_processing : InstancePostProcessing
            Threshold, number of instances and classes.

        Returns
        -------
        InstanceTensors
            Instances by descending confidence, none of them empty, on the device of the prediction.

        Raises
        ------
        KeyError
            If a class name matches no class of the class set.
        ValueError
            If a class name is of stuff.
        """
        device: torch.device = prediction.class_scores.device
        classes: torch.Tensor = torch.from_numpy(
            np.flatnonzero(cls.selected_classes(class_set, post_processing)).astype(np.int64)
        ).to(device)
        pair_scores: torch.Tensor = prediction.class_scores[:, classes].flatten()
        pairs: torch.Tensor = torch.nonzero(pair_scores >= post_processing.confidence_threshold)[:, 0]
        if pairs.shape[0] > post_processing.max_instances:
            pairs = pairs[pair_scores[pairs].topk(post_processing.max_instances).indices]
        if pairs.shape[0] == 0:
            return InstanceTensors.empty(prediction.image_size, class_set, device)
        confidences: torch.Tensor = pair_scores[pairs]
        queries: torch.Tensor = pairs.div(classes.shape[0], rounding_mode="floor")
        class_indices: torch.Tensor = classes[pairs % classes.shape[0]]
        # The pairs of one query share its mask, which is resized once.
        is_used: torch.Tensor = torch.zeros(prediction.mask_logits.shape[0], dtype=torch.bool, device=device)
        is_used[queries] = True
        used_queries: torch.Tensor = torch.nonzero(is_used)[:, 0]
        positions: torch.Tensor = torch.searchsorted(used_queries, queries)
        masks, mask_scores = cls._resized_masks(prediction, used_queries)
        is_kept: torch.Tensor = masks.flatten(1).any(dim=1)[positions]
        if prediction.is_mask_scored:
            confidences = confidences * mask_scores[positions]
            is_kept = is_kept & (confidences >= post_processing.confidence_threshold)
        rows: torch.Tensor = torch.nonzero(is_kept)[:, 0]
        rows = rows[confidences[rows].argsort(descending=True, stable=True)]
        return InstanceTensors(
            masks=masks[positions[rows]],
            confidences=confidences[rows],
            class_indices=class_indices[rows],
            class_set=class_set,
        )

    @staticmethod
    def selected_classes(class_set: ClassSet, post_processing: InstancePostProcessing) -> BoolArray:
        """
        Find the classes a post-processing segments.

        Parameters
        ----------
        class_set : ClassSet
            Classes of the model.
        post_processing : InstancePostProcessing
            Post-processing whose ``class_names`` are resolved.

        Returns
        -------
        BoolArray
            Whether each class is segmented, shape (C,): the named ones, or every thing when none is named.

        Raises
        ------
        KeyError
            If a class name matches no class of the class set.
        ValueError
            If a class name is of stuff, which has no instances.
        """
        is_thing: BoolArray = ThingClassFinder.mask_of(class_set)
        if not post_processing.class_names:
            return is_thing
        is_named: BoolArray = np.zeros(len(class_set), dtype=np.bool_)
        is_named[class_set.indices_of(post_processing.class_names)] = True
        labels: tuple[str, ...] = class_set.labels()
        stuff: list[str] = [labels[index] for index in np.flatnonzero(is_named & ~is_thing).tolist()]
        if stuff:
            raise ValueError(f"stuff has no instances: {stuff}")
        return is_named

    @staticmethod
    def _resized_masks(prediction: QueryPrediction, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masks: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        for part in MapSlicer.slices(queries.shape[0], prediction.image_size):
            logits: torch.Tensor = prediction.placement.to_image(prediction.mask_logits[queries[part]])
            is_inside: torch.Tensor = logits > 0.0
            pixel_counts: torch.Tensor = is_inside.sum(dim=(1, 2)).clamp(min=1)
            scores.append((logits.sigmoid() * is_inside).sum(dim=(1, 2)) / pixel_counts)
            masks.append(is_inside)
        return torch.cat(masks), torch.cat(scores)
