# cli

## Overview

The `segment-images` command, which segments image files and directories and writes the results as files. `segment-images --help` lists every option.

## Components

| Component | Description |
| --------- | ----------- |
| [command.py](./command.py) | `SegmentCommand`, the command and its options. |
| [result_file_writer.py](./result_file_writer.py) | `ResultFileWriter`, which writes the JSON and PNG files of an image. |
| [run_length_encoder.py](./run_length_encoder.py) | `RunLengthEncoder`, which writes masks in the run-length form of COCO. |

## Examples

```bash
segment-images --preset mask_classification/rf_detr/coco_instance_nano --classes person --output-directory results images/
```
