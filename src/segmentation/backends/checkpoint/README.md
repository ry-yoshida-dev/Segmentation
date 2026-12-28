# checkpoint

## Overview

A Hugging Face `transformers` segmentation checkpoint, or its export, from images to the outputs of the network. Both backends run their models through it and only read the outputs differently.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint.py](./checkpoint.py) | `SegmentationCheckpoint`: loading, checks against the settings, and running on images. |
| [family.py](./family.py) | `CheckpointFamily`, what the family enum of a backend must tell. |
| [label_columns.py](./label_columns.py) | `LabelColumns`, the class each output column scores. |
| [pixel_batch.py](./pixel_batch.py) | `PixelBatch`, the images of one forward pass, prepared by the processor of the checkpoint. |
| [input_row.py](./input_row.py) | `InputRow`, what one row of a batch shows: an image, or a window of it. |
| [row_outputs.py](./row_outputs.py) | `RowOutputs`, what the network returned for one row. |
| [module.py](./module.py) | `SegmentationModule`, the network that PyTorch runs and that is exported. |
| [export/](./export/README.md) | What an export holds. |
