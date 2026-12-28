# post_processing

## Overview

How predictions become results, for each task: the `post_processing` section of the settings, which a call of a segmenter may replace.

## Components

| Component | Description |
| --------- | ----------- |
| [collection.py](./collection.py) | `PostProcessing`, the section of all three tasks. |
| [semantic.py](./semantic.py) | `SemanticPostProcessing`: the score a pixel needs to get a class. |
| [instance.py](./instance.py) | `InstancePostProcessing`: threshold, number and classes of instances. |
| [panoptic.py](./panoptic.py) | `PanopticPostProcessing`: thresholds of masks, pixels and overlaps. |
