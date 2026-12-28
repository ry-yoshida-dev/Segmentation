# tasks

## Overview

The three segmentation tasks and the segmenters that run a loaded model for them.

## Components

| Component | Description |
| --------- | ----------- |
| [task.py](./task.py) | `SegmentationTask`, the names of the tasks. |
| [segmenter.py](./segmenter.py) | `Segmenter`, the calls every segmenter has: one image, many, a stream, or device tensors, at once or one after the other. |
| [segmenters/](./segmenters/README.md) | The segmenter of each task. |
