# pixel_classification

## Overview

Models that score every class at every pixel, for semantic segmentation: SegFormer and UPerNet. `parameters.family` names the architecture, and the checkpoint tells the rest, such as the input size.

| `family` | Backbone of the packaged weights | Presets |
| -------- | -------------------------------- | ------- |
| `segformer` | MiT-B0 | [1](../../config/pixel_classification/segformer) |
| `upernet` | ConvNeXt, Swin | [5](../../config/pixel_classification/upernet) |

NVIDIA publishes the larger SegFormer checkpoints as pickles only, so none has a preset. Such a repository loads with `weights.is_pickle_allowed`, which lets the file run code.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `PixelClassificationModel`, the model of the backend. |
| [family.py](./family.py) | `PixelClassificationFamily`, the supported architectures. |
| [parameters.py](./parameters.py) | `PixelClassificationParameters`, the `parameters` section of the settings. |
| [weights/](./weights/README.md) | The published checkpoints of the presets. |
