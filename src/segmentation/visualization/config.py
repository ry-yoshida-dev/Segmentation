from dataclasses import dataclass, field

from image_drawing import DrawerConfig

from .style import SegmentationStyle
from .visualizer import SegmentationVisualizer


@dataclass(frozen=True, kw_only=True)
class VisualizerConfig:
    """
    ``SegmentationVisualizer`` in the shape of a configuration file section, built by any dataclass builder.

    Attributes
    ----------
    style : SegmentationStyle
        Appearance of the drawn regions; by default ``SegmentationStyle()``.
    drawer : image_drawing.DrawerConfig
        Rendering backend and its settings; by default ``PillowDrawer()``.
    """

    style: SegmentationStyle = field(default_factory=SegmentationStyle)
    drawer: DrawerConfig = field(default_factory=DrawerConfig)

    def build(self) -> SegmentationVisualizer:
        """
        Build the visualizer of this configuration.

        Returns
        -------
        SegmentationVisualizer
            Visualizer with the style and drawer of the configuration.
        """
        return SegmentationVisualizer(self.style, self.drawer.build())
