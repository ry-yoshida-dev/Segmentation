# tests

## Overview

Unit tests on tiny random checkpoints built locally, so no weights are downloaded. Tests marked `pretrained` run real weights and are skipped unless `pytest --run-pretrained` is given.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The `--run-pretrained` option and shared fixtures. |
| [tiny_checkpoints.py](./tiny_checkpoints.py) | Tiny configurations and processors of every family. |
| [data/id2label/](./data/id2label) | `id2label` of real checkpoints, one file per class set or numbering. |
| [test_package_import.py](./test_package_import.py) | Import without loading `torch` or `transformers`. |
| [test_class_sets.py](./test_class_sets.py) | Class enums against the labels of real checkpoints, and things against stuff. |
| [test_label_columns.py](./test_label_columns.py) | The class of every output column. |
| [test_settings.py](./test_settings.py) | Settings, every preset, and configuration files. |
| [test_weights.py](./test_weights.py) | Pinned weights, licensing and use policies. |
| [test_checkpoint.py](./test_checkpoint.py) | Loading and checking of checkpoints, and preparing images. |
| [test_decoders.py](./test_decoders.py) | Predictions made by hand into the results of each task. |
| [test_post_processing_parity.py](./test_post_processing_parity.py) | Results against the post-processing of `transformers`, whole and in slices. |
| [test_results.py](./test_results.py) | Result types and what they derive. |
| [test_segmenters.py](./test_segmenters.py) | Every family and task, on images and on tensors (CUDA and MPS when available). |
| [test_export.py](./test_export.py) | ONNX and in-process Triton round trips of every family. |
| [test_visualizer.py](./test_visualizer.py) | Drawing, colors, labels and sizes. |
| [test_cli.py](./test_cli.py) | The `segment-images` command and its files. |
| [test_pretrained.py](./test_pretrained.py) | Real checkpoints on a photo of COCO. |
