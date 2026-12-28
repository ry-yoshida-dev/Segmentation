from collections.abc import Mapping
from typing import ClassVar

import torch


class SegmentationModule(torch.nn.Module):
    """
    A ``transformers`` segmentation model reduced to one input and the outputs that are used: the model PyTorch runs and
    ``SegmentationExporter`` writes to ONNX, so every runtime gives the same outputs.
    """

    PIXEL_VALUES: ClassVar[str] = "pixel_values"
    INPUT_NAMES: ClassVar[tuple[str, ...]] = (PIXEL_VALUES,)

    def __init__(self, model: torch.nn.Module, output_names: tuple[str, ...]) -> None:
        """
        Parameters
        ----------
        model : torch.nn.Module
            Model taking ``pixel_values`` and returning its outputs by name.
        output_names : tuple[str, ...]
            Outputs to return.
        """
        super().__init__()
        self.model: torch.nn.Module = model
        self.output_names: tuple[str, ...] = output_names

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Run the model on a batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Processed images of one size, shape (B, 3, H, W).

        Returns
        -------
        tuple[torch.Tensor, ...]
            Outputs in the order of ``output_names``, the first axis being the batch.
        """
        outputs: Mapping[str, torch.Tensor] = self.model(pixel_values=pixel_values)
        return tuple(outputs[name] for name in self.output_names)
