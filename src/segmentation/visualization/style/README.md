# style

## Overview

Frozen, validated settings of the look of drawn regions. `SegmentationStyle` gathers them, and is built directly from the `visualizer.style` section of a configuration.

## Components

| Component | Description |
| --------- | ----------- |
| [appearance.py](./appearance.py) | `SegmentationStyle`, everything about the look of drawn regions. |
| [color_mode.py](./color_mode.py) | `ColorMode`, coloring by class, by region or with one color. |
| [label_format.py](./label_format.py) | `LabelFormat`, the class name and confidence parts of a label. |
