# classes

## Overview

The classes the results name. `dataset_class_set` of the settings chooses those of a public dataset, whose enums are in [SegmentationFormat](https://github.com/ry-yoshida-dev/SegmentationFormat) and [ObjectDetectionFormat](https://github.com/ry-yoshida-dev/ObjectDetectionFormat); a model trained on other data reports the names its checkpoint holds. Either tells things, whose instances are separate, from stuff, such as sky.

## Components

| Component | Description |
| --------- | ----------- |
| [dataset.py](./dataset.py) | `DatasetClassSet`, the public datasets to choose from. |
| [custom/](./custom/README.md) | The classes of a model trained on its own dataset. |
| [thing_finder.py](./thing_finder.py) | `ThingClassFinder`, which tells the things of any class set. |

## Examples

```python
result.class_indices == CocoPanopticClass.PERSON
CocoPanopticClass.PERSON.is_thing  # True
DatasetClassSet.ADE20K.class_type.labels()
```
