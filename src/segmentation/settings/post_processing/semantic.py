from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class SemanticPostProcessing:
    """
    How the class scores of the pixels become a class map.

    Attributes
    ----------
    score_threshold : float
        Lowest score of the best class of a pixel for the pixel to get it; pixels below are ``SemanticResult.NO_CLASS``,
        as are those where a background the model was trained with is best.
        Scores are probabilities for ``pixel_classification``; for ``mask_classification`` they are sums over the masks
        that cover the pixel, which only compare within one model.

    Raises
    ------
    ValueError
        If ``score_threshold`` is outside ``[0, 1]``.
    """

    score_threshold: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError(f"score_threshold must be in [0, 1]. got {self.score_threshold}")
