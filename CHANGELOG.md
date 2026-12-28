# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `iter_segment_tensors` of every segmenter, which keeps the results of one image at a time on the device.
- `SegmentationModel.check_image_size`, which refuses an image too elongated for the input. Own subclasses need not
  implement it; without it every image is taken.
- `InstanceResult.select` documents that it also takes a mask of the instances.

### Changed

- Needs DictConfigHandler 0.3.1, ImageContainer 0.5.1, ImageTools 0.3.0, InferenceEngine 0.8.0, ModelDownloader 0.6.0 and ModelLoader 0.2.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** checkpoints whose image processor cuts off edges of images are refused when they are loaded or exported;
  their results were stretched over the whole image although the model never saw its edges.
- **Breaking:** `stuff_class_names` naming a placeholder column such as `background` is refused; it was ignored.
- **Breaking:** `InstanceResult.select` raises `IndexError` for negative rows, which counted from the end.
- **Breaking:** `segment-images` refuses an output directory where a map or JSON file would replace any of the images,
  also through a link.
- **Breaking:** `segment-images` refuses images whose names differ only in case or Unicode form, such as `A.jpg` and
  `a.png`, on every system; rename one, or run them into separate output directories.
- **Breaking:** checkpoints that split images into windows refuse images more than 32 times longer than wide or high;
  their class maps took 157 MB per window with 150 classes, 47 GB for an image of 3000x10. Cut such an image into parts.
- `segment_images` checks every image before the first is segmented.
- **Breaking:** `SegmentationModel.predict` returns an iterable to be read once, no list, so that class maps joined from
  windows are held for one image at a time. Callers that index it or read it twice take `list(model.predict(...))`; own
  subclasses may still return a list.
- A checkpoint that splits images into windows is refused for other tasks than semantic segmentation before its weights
  are loaded, and also by the exporter.

### Fixed

- Semantic results of a checkpoint with a `background` column gave every pixel a class: with one class beside the
  background, that class at score 1. Pixels the background wins are now `SemanticResult.NO_CLASS`.
- Pixels whose scores are not numbers got the first class; they are now `SemanticResult.NO_CLASS`.
- Masks of RF-DETR checkpoints whose processor pads its input were stretched over the image with the padding, and so
  were class maps of `pixel_classification`.
- Panoptic masks that keep exactly the fraction `overlap_threshold` of their pixels were dropped, with 1 those that lose
  no pixel.
- Decoding stays within its memory bound when the model input is larger than the image, and when masks are combined into
  class maps.
- An image so elongated that its shorter side vanishes at the size of the input is named in a `ValueError`,
  by `segment_tensors` before anything is computed. `segment-images` skips such an image like a broken file; it stopped
  the run, losing the results of the images in the same mini-batch.
- Results made on the CPU by `to_result` shared the memory of their tensors, so editing one changed the other.
- `iter_segment_images` gave the frames of a mini-batch the pixels of the last one when the stream reuses one array.
- `segment-images` ended with a traceback, or with a bare error number, when the device is missing, a file is damaged or
  no YAML, or the output directory cannot be written; it now names the cause, for the directory before loading the model.

## [0.2.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `SegmentationExportManifest` | `ExportedSegmentationModels` |
  | `backends.checkpoint.export.manifest` | `backends.checkpoint.export.models` |

## [0.1.0] - 2026-12-28

### Added

- `SemanticSegmenter`, `InstanceSegmenter` and `PanopticSegmenter`, on images and on device tensors.
- Backend `mask_classification` with EoMT (DINOv2 and DINOv3), Mask2Former and RF-DETR-Seg, and backend
  `pixel_classification` with SegFormer and UPerNet, on PyTorch, ONNX Runtime and Triton.
- 44 presets with pinned weights and declared licensing, `SegmentationConfig` for Hydra, `SegmentationExporter`,
  `SegmentationVisualizer` and the `segment-images` command.
