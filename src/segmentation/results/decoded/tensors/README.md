# tensors

## Overview

Results of one image as torch tensors on the device that computed them; `to_result` copies one to the host.

## Components

| Component | Description |
| --------- | ----------- |
| [semantic.py](./semantic.py) | `SemanticTensors`. |
| [instance.py](./instance.py) | `InstanceTensors`. |
| [panoptic.py](./panoptic.py) | `PanopticTensors`. |
