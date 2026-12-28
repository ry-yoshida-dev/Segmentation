# segmentation

## Overview

Segmentation that does not depend on the model: settings choose a backend and its weights, `SegmentationModelLoader` loads the model, and the segmenter of a task turns its predictions into results. Everything about one backend is under `backends/`; the rest is used by every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [settings/](./settings/README.md) | What a caller starts from: the settings of a model, the packaged presets and configuration files. |
| [backends/](./backends/README.md) | The models, their downloadable weights and the loader. |
| [tasks/](./tasks/README.md) | The segmenters, which callers run: one for each task. |
| [postprocessing/](./postprocessing/README.md) | From predictions to the results of each task. |
| [results/](./results/README.md) | What a model predicts, and the class maps, instances and segments decoded from it. |
| [classes/](./classes/README.md) | The classes models report: those of public datasets, and custom ones. |
| [config/](./config/README.md) | The YAML presets, by backend and family. |
| [export/](./export/README.md) | `SegmentationExporter`, which exports a checkpoint to ONNX for ONNX Runtime or a Triton server. |
| [visualization/](./visualization/README.md) | Drawing of results on images. |
| [cli/](./cli/README.md) | The `segment-images` command. |
| [utils/](./utils/README.md) | Helpers that several of these use. |

## Examples

```python
model = SegmentationModelLoader.load(SEGMENTATION_PRESETS.load("mask_classification/eomt/coco_panoptic_small_640"))
panoptic = PanopticSegmenter(model).segment(image)
semantic = SemanticSegmenter(model).segment_images(images)
```
