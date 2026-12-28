# visualization

## Overview

Drawing of the results of any task on their image: tinted and outlined regions with labels that avoid each other. Sizes are relative to the image, so drawings look alike at every resolution.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](./visualizer.py) | `SegmentationVisualizer`. |
| [style/](./style/README.md) | `SegmentationStyle` and its parts, the look of drawn regions. |
| [regions.py](./regions.py) | `DrawnRegions`, the masks of a result of any task. |
| [config.py](./config.py) | `VisualizerConfig`, the `visualizer` section of a configuration file. |

## Examples

```python
drawing = SegmentationVisualizer().draw(image, result)  # PIL image in, PIL image out
SegmentationVisualizer(SegmentationStyle(color_mode=ColorMode.BY_REGION)).draw(
    frame, result, channel_order=ChannelOrder.BGR
)
```
