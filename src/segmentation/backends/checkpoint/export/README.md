# export

## Overview

What `SegmentationExporter` writes for a checkpoint, and reads back when the export is loaded.

## Components

| Component | Description |
| --------- | ----------- |
| [models.py](./models.py) | `ExportedSegmentationModels`, the record of family, source weights and runtime next to an exported model. |
| [onnx/](./onnx/README.md) | The parts of a checkpoint that go into an ONNX export. |
