# decode

## Overview

One decoder per task, which turns the prediction of an image into the result of the task. The methods are those of the evaluation code of the model authors; the `post_process_*` methods of Hugging Face `transformers` differ in three points:

- An instance is a mask with a class, so one mask can be reported with two classes when both pass the threshold. `transformers` keeps the best class of a mask for EoMT.
- Padding of the model input is cut off for every task.
- Masks of Mask2Former are resized before they are cut at their threshold.

## Components

| Component | Description |
| --------- | ----------- |
| [semantic.py](./semantic.py) | `SemanticDecoder`: the best class of every pixel. |
| [instance.py](./instance.py) | `InstanceDecoder`: the masks that are confident enough. |
| [panoptic.py](./panoptic.py) | `PanopticDecoder`: segments that do not overlap. |
