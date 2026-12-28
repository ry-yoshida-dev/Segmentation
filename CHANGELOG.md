# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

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
