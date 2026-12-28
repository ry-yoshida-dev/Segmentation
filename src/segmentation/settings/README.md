# settings

## Overview

What a caller chooses: the model with everything it runs with, in code, from a packaged preset or from a configuration file.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `SegmentationModelSettings`: backend, weights, task, classes, post-processing and runtime. |
| [post_processing/](./post_processing/README.md) | The thresholds of each task. |
| [presets.py](./presets.py) | `SEGMENTATION_PRESETS`, the packaged YAML presets. |
| [config_file.py](./config_file.py) | `SegmentationConfig`, a whole configuration file, e.g. one composed by Hydra. |

## Examples

```python
settings = SEGMENTATION_PRESETS.load("mask_classification/eomt/coco_panoptic_small_640")
settings = dataclasses.replace(settings, execution=RuntimeSettings(device=Device.CUDA, batch_size=16))
```
