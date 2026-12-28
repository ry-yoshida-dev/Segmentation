# onnx

## Overview

Export of a checkpoint of any family to ONNX, for ONNX Runtime or a Triton Inference Server. An export takes inputs of one size, so a checkpoint is refused if its image processor gives images of different shapes inputs of different sizes.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `SegmentationExporter`. |

## Examples

```python
SegmentationExporter().export(settings, Path("exports/eomt_small"))
```
