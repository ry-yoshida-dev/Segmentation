# raw

## Overview

What a model of any backend predicts for one image, before it is decoded for a task: the return type of `SegmentationModel.predict`.

## Components

| Component | Description |
| --------- | ----------- |
| [query.py](./query.py) | `QueryPrediction`: masks with a score per class each. |
| [pixel.py](./pixel.py) | `PixelPrediction`: a score per class for every pixel. |
| [mask_placement.py](./mask_placement.py) | `MaskPlacement`, where predicted masks lie in the image. |
