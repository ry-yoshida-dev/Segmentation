# segmenters

## Overview

The segmenter of each task. Several may share one model that was trained for panoptic segmentation.

## Components

| Component | Description |
| --------- | ----------- |
| [semantic.py](./semantic.py) | `SemanticSegmenter`: a class for every pixel. |
| [instance.py](./instance.py) | `InstanceSegmenter`: a mask for every object. |
| [panoptic.py](./panoptic.py) | `PanopticSegmenter`: segments that divide the image. |

## Examples

```python
semantic = SemanticSegmenter(model).segment(image)
instances = InstanceSegmenter(model).segment(image, InstancePostProcessing(class_names=("person",)))
```
