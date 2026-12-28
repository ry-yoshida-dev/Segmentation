# weights

## Overview

The published checkpoints the `mask_classification` presets name, one file for each family: each a Hugging Face repository pinned to a commit with the digest of every file, its license, the terms of the datasets it was trained on (backbone pre-training included) and the authors to credit. Each file cites its sources, read in December 2026.

| Family | License of the weights | Commercial use by that license |
| ------ | ---------------------- | ------------------------------ |
| `eomt` | MIT | allowed |
| `eomt_dinov3` | MIT and the DINOv3 License | conditional: not for the end uses the DINOv3 License lists, such as military ones |
| `mask2former` | CC BY-NC 4.0 | prohibited |
| `rf_detr` | Apache-2.0 | allowed |

Whether dataset terms reach trained weights is legally unsettled, so what they leave open is `Permission.UNSPECIFIED`:

| Terms | Commercial use | Non-research use |
| ----- | -------------- | ---------------- |
| [COCO](https://cocodataset.org/#termsofuse) | unspecified | allowed |
| [ADE20K](https://ade20k.csail.mit.edu/terms/) | unspecified | unspecified |
| [Cityscapes](https://www.cityscapes-dataset.com/license/), which name models trained on the data | prohibited | allowed |
| [Objects365](https://www.objects365.org/download.html) | unspecified | unspecified |
| [ImageNet](https://image-net.org/download.php) | unspecified | unspecified |

DINOv3 was also trained on Mapillary Street-level Sequences, whose terms are not declared, since `license_kit` does not define them.

## Components

| Component | Description |
| --------- | ----------- |
| [eomt.py](./eomt.py) | EoMT of `tue-mps` with DINOv2: COCO, ADE20K and Cityscapes. |
| [eomt_dinov3.py](./eomt_dinov3.py) | EoMT of `tue-mps` with DINOv3: COCO and ADE20K. |
| [mask2former.py](./mask2former.py) | Mask2Former of `facebook` with Swin: COCO, ADE20K and Cityscapes. |
| [rf_detr.py](./rf_detr.py) | RF-DETR-Seg of `Roboflow`: Objects365, then COCO. |
| [licenses.py](./licenses.py) | The DINOv3 License. |
