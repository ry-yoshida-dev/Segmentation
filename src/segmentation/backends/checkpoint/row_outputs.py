from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .input_row import InputRow


@dataclass(frozen=True, eq=False)
class RowOutputs:
    """
    What the network returned for one row of its input.

    Attributes
    ----------
    row : InputRow
        What the row shows.
    values : Mapping[str, torch.Tensor]
        Outputs of the row by name in ``float32``, without the batch axis.
    """

    row: InputRow
    values: Mapping[str, torch.Tensor]
