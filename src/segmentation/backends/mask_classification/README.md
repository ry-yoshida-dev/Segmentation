# mask_classification

## Overview

Models that predict a set of masks, each with a score for every class: EoMT, Mask2Former and RF-DETR-Seg. `parameters.family` names the architecture, and the checkpoint tells the rest, such as the input size.

| `family` | Tasks | Presets |
| -------- | ----- | ------- |
| `eomt` | semantic, instance, panoptic | [10](../../config/mask_classification/eomt) |
| `eomt_dinov3` | semantic, instance, panoptic | [7](../../config/mask_classification/eomt_dinov3) |
| `mask2former` | semantic, instance, panoptic | [15](../../config/mask_classification/mask2former) |
| `rf_detr` | instance | [6](../../config/mask_classification/rf_detr) |

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `MaskClassificationModel`, the model of the backend. |
| [family.py](./family.py) | `MaskClassificationFamily`, the supported architectures. |
| [parameters.py](./parameters.py) | `MaskClassificationParameters`, the `parameters` section of the settings. |
| [window_merger.py](./window_merger.py) | `WindowMerger`, for EoMT checkpoints that see an image as overlapping windows. |
| [weights/](./weights/README.md) | The published checkpoints of the presets. |

## Examples

A checkpoint trained on classes of its own, of which two are stuff:

```yaml
model:
  backend: mask_classification
  parameters:
    family: mask2former
    stuff_class_names: [floor, wall]
  weights:
    name: checkpoints/warehouse
  task: panoptic
  dataset_class_set: null
```
