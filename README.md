# Segmentation

## Overview

`segmentation` puts supervised segmentation models behind one interface, so that models are swapped and compared by configuration alone. A model is loaded from `SegmentationModelSettings`, normally a YAML [preset](src/segmentation/config/README.md), and run by the segmenter of a task:

| Task | Segmenter | Result |
| ---- | --------- | ------ |
| `semantic` | `SemanticSegmenter` | A class for every pixel |
| `instance` | `InstanceSegmenter` | A mask, class and confidence for every object |
| `panoptic` | `PanopticSegmenter` | One segment for every pixel: each object, and each background class such as sky |

A model trained for panoptic segmentation runs with all three segmenters, any other with that of its own task. Classes are indices of an enum such as `CocoPanopticClass`, the same for every model trained on that dataset.

| `backend` | `family` | Models | Tasks | Classes of the packaged weights | License of the weights |
| --------- | -------- | ------ | ----- | ------------------------------- | ---------------------- |
| [`mask_classification`](src/segmentation/backends/mask_classification/README.md) | `eomt` | EoMT, DINOv2 backbone | all | COCO, ADE20K, Cityscapes | MIT |
| | `eomt_dinov3` | EoMT, DINOv3 backbone | all | COCO, ADE20K | MIT and DINOv3 License |
| | `mask2former` | Mask2Former, Swin backbone | all | COCO, ADE20K, Cityscapes | CC BY-NC 4.0 |
| | `rf_detr` | RF-DETR-Seg | instance | COCO | Apache-2.0 |
| [`pixel_classification`](src/segmentation/backends/pixel_classification/README.md) | `segformer` | SegFormer B0 | semantic | ADE20K | NVIDIA, research or evaluation only |
| | `upernet` | UPerNet, ConvNeXt or Swin backbone | semantic | ADE20K | MIT |

Every model runs on PyTorch and, after an export, on ONNX Runtime or a Triton Inference Server. The preset names say the dataset, the task and the size: `mask_classification/eomt/coco_panoptic_small_640`.

Every preset names pinned weights, verified when downloaded, whose license and terms of the training data ([mask_classification](src/segmentation/backends/mask_classification/weights/README.md), [pixel_classification](src/segmentation/backends/pixel_classification/weights/README.md)) are declared; an intended use can be checked against them before anything is downloaded. Local weights and other Hugging Face repositories of these families load too.

## Installation

Released on the `ry-yoshida-dev` package index:

```bash
uv pip install segmentation --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install "segmentation[onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # ONNX Runtime and ONNX export; use onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT
uv pip install "segmentation[onnx,triton]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # also the Triton Inference Server client
```

## Usage

```python
from segmentation import (
    SEGMENTATION_PRESETS,
    InstancePostProcessing,
    InstanceSegmenter,
    PanopticSegmenter,
    SegmentationModelLoader,
    SemanticSegmenter,
)

model = SegmentationModelLoader.load(SEGMENTATION_PRESETS.load("mask_classification/eomt/coco_panoptic_small_640"))

panoptic = PanopticSegmenter(model).segment(image)  # PIL image or an image-container image
print(panoptic.class_names, panoptic.is_thing, panoptic.pixel_counts())
is_first_segment = panoptic.segment_map == 0  # (H, W)

instances = InstanceSegmenter(model).segment(
    image, InstancePostProcessing(confidence_threshold=0.6, class_names=("person", "car"))
)
print(instances.masks.shape, instances.confidences, instances.xyxy)  # (N, H, W), (N,), (N, 4)

for semantic in SemanticSegmenter(model).iter_segment_images(video_frames):  # one mini-batch at a time
    sky = semantic.mask_of("sky-other-merged")
```

Keep images and results on the GPU for a next stage there:

```python
frames = frames_uint8.cuda()  # (B, 3, H, W) RGB uint8, e.g. decoded on the GPU
for tensors in InstanceSegmenter(model).iter_segment_tensors(frames):  # segment_tensors gives a list
    tensors.masks  # bool (N, H, W) on the device of the model
    result = tensors.to_result()  # NumPy
```

Draw results of any task:

```python
from segmentation import SegmentationStyle, SegmentationVisualizer

drawing = SegmentationVisualizer(SegmentationStyle(mask_opacity=0.4)).draw(image, panoptic)
```

Check an intended use against the licensing before anything is downloaded:

```python
from license_kit import IntendedUse, UsePolicy
from model_downloader import ModelDownloader

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=True,
    is_offered_over_network=False,
)
settings = SEGMENTATION_PRESETS.load("mask_classification/mask2former/coco_instance_swin_tiny")
SegmentationModelLoader.load(settings, ModelDownloader(use_policy=UsePolicy(intended_use=use)))  # UseRestrictionError
```

Build everything from one [Hydra](https://hydra.cc) config with `SegmentationConfig`, whose sections map one-to-one onto dataclasses. Only `model` is required:

```yaml
# conf/config.yaml
defaults:
  - config@_global_: mask_classification/rf_detr/coco_instance_small  # any packaged preset
  - _self_

hydra:
  searchpath:
    - pkg://segmentation

model_downloader:
  hub_settings:
    is_offline: false

visualizer:
  style:
    mask_opacity: 0.4
```

```python
import hydra
from omegaconf import DictConfig

from segmentation import InstanceSegmenter, SegmentationConfig, SegmentationModelLoader


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    config = SegmentationConfig.from_config(cfg)
    segmenter = InstanceSegmenter(SegmentationModelLoader.load(config.model, config.model_downloader))
    visualizer = config.visualizer.build()
```

```bash
python app.py model.post_processing.instance.confidence_threshold=0.4 model.execution.device=cuda
```

Export a checkpoint once, then run it on ONNX Runtime:

```python
import dataclasses
from pathlib import Path

from inference_engine import RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings

from segmentation import SegmentationExporter

settings = SEGMENTATION_PRESETS.load("mask_classification/rf_detr/coco_instance_small")
SegmentationExporter().export(settings, Path("exports/rf_detr_small"))
exported = dataclasses.replace(
    settings,
    weights=WeightsSettings(name="exports/rf_detr_small"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
model = SegmentationModelLoader.load(exported)
```

Segment files and directories from the command line, writing a JSON file per image, and an index map as PNG for semantic and panoptic results:

```bash
segment-images --preset mask_classification/eomt/coco_panoptic_small_640 --output-directory results images/
segment-images --preset mask_classification/eomt/coco_panoptic_small_640 --task instance --classes person car \
    --output-directory results images/
segment-images --list-presets
```
