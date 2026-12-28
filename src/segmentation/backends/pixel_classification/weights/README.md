# weights

## Overview

The published checkpoints the `pixel_classification` presets name, one file for each family: each a Hugging Face repository pinned to a commit with the digest of every file, its license, the terms of the datasets it was trained on (backbone pre-training included) and the authors to credit. Each file cites its sources, read in December 2026.

| Family | License of the weights | Commercial use by that license |
| ------ | ---------------------- | ------------------------------ |
| `segformer` | NVIDIA Source Code License for SegFormer | prohibited: research or evaluation only |
| `upernet` | MIT | allowed |

All were trained on ImageNet and [ADE20K](https://ade20k.csail.mit.edu/terms/), whose terms leave commercial and other non-research use of trained weights open, declared as `Permission.UNSPECIFIED`.

## Components

| Component | Description |
| --------- | ----------- |
| [segformer.py](./segformer.py) | SegFormer B0 of `nvidia`. |
| [upernet.py](./upernet.py) | UPerNet of `openmmlab` with ConvNeXt and Swin. |
| [licenses.py](./licenses.py) | The license of NVIDIA for SegFormer. |
