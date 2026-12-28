# config

## Overview

YAML presets, each naming weights with the settings they run with, loaded with `SEGMENTATION_PRESETS.load("mask_classification/eomt/coco_panoptic_small_640")`, `segment-images --preset mask_classification/eomt/coco_panoptic_small_640`, or `config@_global_: mask_classification/eomt/coco_panoptic_small_640` in the defaults list of a Hydra config whose `hydra.searchpath` holds `pkg://segmentation`. The folders mirror `backend` and its `family`; a file is named by dataset, task and model size. Every field of `SegmentationModelSettings` is written out, so a Hydra override of any needs no `+`.

To run other weights, replace `weights.name` and state their license in `weights.license`. Thresholds are starting points: 0.5 for instances, and 0.8 for panoptic segments, as in the reference implementations. Lower `execution.batch_size` if memory runs out.

## Components

| Component | Presets |
| --------- | ------- |
| [mask_classification/eomt/](./mask_classification/eomt) | `coco_panoptic_{small,base,large}_640`, `coco_panoptic_large_1280`, `coco_instance_large_{640,1280}`, `ade20k_panoptic_large_{640,1280}`, `ade20k_semantic_large_512`, `cityscapes_semantic_large_1024` |
| [mask_classification/eomt_dinov3/](./mask_classification/eomt_dinov3) | `coco_panoptic_{small,base,large}_640`, `coco_panoptic_large_1280`, `coco_instance_large_{640,1280}`, `ade20k_semantic_large_512` |
| [mask_classification/mask2former/](./mask_classification/mask2former) | `coco_panoptic_swin_{tiny,small,base}`, `coco_instance_swin_{tiny,small,base,large}`, `ade20k_panoptic_swin_large`, `ade20k_semantic_swin_{small,base,large}`, `cityscapes_panoptic_swin_large`, `cityscapes_semantic_swin_{tiny,small,large}` |
| [mask_classification/rf_detr/](./mask_classification/rf_detr) | `coco_instance_{nano,small,medium,large,xlarge,xxlarge}` |
| [pixel_classification/segformer/](./pixel_classification/segformer) | `ade20k_semantic_b0` |
| [pixel_classification/upernet/](./pixel_classification/upernet) | `ade20k_semantic_convnext_{tiny,base}`, `ade20k_semantic_swin_{small,base,large}` |

## Examples

```yaml
model:
  weights:
    name: rf-detr-seg-nano
  task: instance
  dataset_class_set: coco80
  post_processing:
    instance:
      confidence_threshold: 0.5
      max_instances: 100
      class_names: [person, car]
```
