from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class InstancePostProcessing:
    """
    Which of the scored masks of a model become instances.

    The classes are restricted first, so ``max_instances`` counts only instances of ``class_names``.

    Attributes
    ----------
    confidence_threshold : float
        Minimum confidence of an instance, in ``[0, 1]``.
    max_instances : int
        Most instances per image, those with the highest class scores.
    class_names : tuple[str, ...]
        Classes to segment, by name or alias of the model's class set; empty segments every thing class.

    Raises
    ------
    ValueError
        If ``confidence_threshold`` is outside ``[0, 1]``, ``max_instances`` is not positive, or ``class_names``
        repeats a name.
    """

    confidence_threshold: float = 0.5
    max_instances: int = 100
    class_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(f"confidence_threshold must be in [0, 1]. got {self.confidence_threshold}")
        if self.max_instances <= 0:
            raise ValueError(f"max_instances must be positive. got {self.max_instances}")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError(f"class_names must not repeat a name. got {self.class_names}")
