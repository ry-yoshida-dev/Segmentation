# backends

## Overview

The implementations `backend` of the settings chooses from. They differ in what the network predicts: a set of masks with a class each, or a class for every pixel.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `SegmentationBackend`, the names of the backends. |
| [model.py](./model.py) | `SegmentationModel`, the loaded model every backend implements. |
| [loader.py](./loader.py) | `SegmentationModelLoader`, which loads the model of the settings. |
| [weights.py](./weights.py) | `SEGMENTATION_WEIGHTS`, the downloadable weights of every backend. |
| [mask_classification/](./mask_classification/README.md) | EoMT, Mask2Former and RF-DETR-Seg. |
| [pixel_classification/](./pixel_classification/README.md) | SegFormer and UPerNet. |
| [checkpoint/](./checkpoint/README.md) | Running a Hugging Face `transformers` checkpoint or its export, which both backends do. |
