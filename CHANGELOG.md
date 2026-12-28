# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `iter_segment_tensors` of every segmenter, which keeps the results of one image at a time on the device.
- **Breaking** for own subclasses of `SegmentationModel`, which must implement it: `check_image_size` refuses an image too
  elongated for the input.

### Changed

- **Breaking:** checkpoints whose image processor cuts off edges of images are refused when they are loaded or exported;
  their results were stretched over the whole image although the model never saw its edges.
- **Breaking:** `stuff_class_names` naming a placeholder column such as `background` is refused; it was ignored.
- **Breaking:** `InstanceResult.select` raises `IndexError` for negative rows, which counted from the end.
- **Breaking:** `segment-images` refuses an output directory where a map would replace its image.
- **Breaking:** `SegmentationModel.predict` returns an iterable to be read once, no list, so that class maps joined from
  windows are held for one image at a time.
- A checkpoint that splits images into windows is refused for other tasks than semantic segmentation before its weights
  are loaded, and also by the exporter.

### Fixed

- Semantic results of a checkpoint with a `background` column gave every pixel a class: with one class beside the
  background, that class at score 1. Pixels the background wins are now `SemanticResult.NO_CLASS`.
- Pixels whose scores are not numbers got the first class; they are now `SemanticResult.NO_CLASS`.
- Masks of RF-DETR checkpoints whose processor pads its input were stretched over the image with the padding, and so
  were class maps of `pixel_classification`.
- With `overlap_threshold` 1, panoptic masks that lose no pixel were dropped.
- Decoding stays within its memory bound when the model input is larger than the image, and when masks are combined into
  class maps.
- An image so elongated that its shorter side vanishes at the size of the input is named in a `ValueError`,
  by `segment_tensors` before anything is computed. `segment-images` skips such an image like a broken file; it stopped
  the run, losing the results of the images in the same mini-batch.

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
