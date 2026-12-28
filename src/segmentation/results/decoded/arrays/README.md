# arrays

## Overview

Results of one image as NumPy arrays.

## Components

| Component | Description |
| --------- | ----------- |
| [semantic.py](./semantic.py) | `SemanticResult`: the class and score of every pixel. |
| [instance.py](./instance.py) | `InstanceResult`: a mask, class and confidence for every object. |
| [panoptic.py](./panoptic.py) | `PanopticResult`: the segment of every pixel, with a class and confidence for every segment. |
| [scored_regions.py](./scored_regions.py) | `ScoredRegions`, what instances and segments share. |

## Examples

```python
people = instances.select(instances.rows_of_classes(["person"]))
panoptic.class_map()  # (H, W), as a semantic result has
semantic.mask_of("road")  # (H, W)
```
