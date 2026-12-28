from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class PanopticPostProcessing:
    """
    Which of the scored masks of a model become segments, and where they overlap which one keeps the pixels.

    Attributes
    ----------
    confidence_threshold : float
        Minimum class score of a mask, in ``[0, 1]``.
    mask_threshold : float
        Minimum probability of a pixel to belong to a mask, in ``[0, 1]``.
    overlap_threshold : float
        Smallest fraction of its own pixels a mask must keep against higher-scored masks, in ``[0, 1]``; masks that
        lose more are dropped, so 1 keeps only masks that lose nothing.

    Raises
    ------
    ValueError
        If a threshold is outside ``[0, 1]``.
    """

    confidence_threshold: float = 0.8
    mask_threshold: float = 0.5
    overlap_threshold: float = 0.8

    def __post_init__(self) -> None:
        thresholds: tuple[float, ...] = (self.confidence_threshold, self.mask_threshold, self.overlap_threshold)
        if not all(0.0 <= threshold <= 1.0 for threshold in thresholds):
            raise ValueError(
                f"confidence_threshold, mask_threshold and overlap_threshold must be in [0, 1]. got {thresholds}"
            )
