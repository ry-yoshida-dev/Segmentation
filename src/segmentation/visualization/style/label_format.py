from collections.abc import Sequence
from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class LabelFormat:
    """
    Text of each region's label: class name and confidence, in that order, such as ``"person 92%"``.

    Attributes
    ----------
    is_class_name_shown : bool
        Whether to show the class name.
    is_confidence_shown : bool
        Whether to show the confidence as a percentage; the regions of semantic results have none.
    confidence_decimals : int
        Decimal places of the percentage.
    separator : str
        Text between the parts.

    Raises
    ------
    ValueError
        If ``confidence_decimals`` is negative or ``separator`` holds a line break.
    """

    is_class_name_shown: bool = True
    is_confidence_shown: bool = True
    confidence_decimals: int = 0
    separator: str = " "

    def __post_init__(self) -> None:
        if self.confidence_decimals < 0:
            raise ValueError(f"confidence_decimals must not be negative. got {self.confidence_decimals}")
        if any(character in self.separator for character in "\r\n"):
            raise ValueError("separator must not hold line breaks.")

    def texts(self, class_names: Sequence[str], confidences: Float64Array | None) -> list[str]:
        """
        Format the label text of each region.

        Parameters
        ----------
        class_names : Sequence[str]
            Class name of each region.
        confidences : Float64Array | None
            Confidence of each region in ``[0, 1]``, shape (N,); None when regions have none.

        Returns
        -------
        list[str]
            One text per region; empty when every part is hidden.
        """
        names: list[list[str]] = [[name] if self.is_class_name_shown else [] for name in class_names]
        if self.is_confidence_shown and confidences is not None:
            for parts, percentage in zip(names, (confidences * 100.0).tolist(), strict=True):
                parts.append(f"{percentage:.{self.confidence_decimals}f}%")
        return [self.separator.join(parts) for parts in names]
