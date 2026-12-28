"""
RF-DETR segmentation checkpoints published by Roboflow. The README of the RF-DETR repository releases every segmentation
size, Nano to 2XLarge, under Apache-2.0, as the model cards declare. The RF-DETR paper pre-trains its models on
Objects365 before fine-tuning on COCO.

Backbone: DINOv2 (RF-DETR paper), trained on LVD-142M (DINOv2 ``MODEL_CARD.md``), which holds all of ImageNet-22K as is
(DINOv2 paper, arXiv:2304.07193, Table 15), so ImageNet-21K is declared.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digest of
``model.safetensors`` is the Hub's LFS object id, those of the other files the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="Roboflow",
    origin=WorkOrigin(
        authors="Isaac Robinson et al., Roboflow",
        project_url="https://github.com/roboflow/rf-detr",
        paper_url="https://arxiv.org/abs/2511.09554",
    ),
    weights_license=License.APACHE_2_0,
)

RF_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "rf-detr-seg-nano",
        "472badbc863609789ce1f69311244c670bdfd2b9",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="769bf8c0d180f3a4d0dc7fedfbfe561023d1b00754e669b6aac16d713b8c4050",
                size_bytes=134376252,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="b35addc90a2c9e919c2f381d777024315e3ba203df8f11ec76bcab4e70aa85ce",
                size_bytes=5778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="3482ec4d8f229bcbcc49a9f8483d731bb691cd6907bacbaffd8123ca20877e46",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-seg-small",
        "f4dbd7b1421861b638a68ceb50dbde7d64395307",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="1cfe10da7c4f13453d4ebb061f73e856fbbf563ca2e09d9035e0826d7c982a5b",
                size_bytes=134910788,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="ed122e9233d559ab8b8552e192cda5e57a87d2ccb30d7f926ead280f0ee819aa",
                size_bytes=5778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="d7a4562ce4ebbbba4904e82edcb415f3f7637c0b9e98752d2cbc6a06bdf25740",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-seg-medium",
        "f9bac6edd3c55fb39f765c3425464dccfde0d503",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="0b1656792d51e2ecfaa49434248c0093bac883f9b75723e04a1ba23f45666d64",
                size_bytes=142846748,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="06ec0a120caa83a73847f966cc0ac20b4faaf063a4876f830fc353d7dd561f4e",
                size_bytes=5778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="54287bdd487c98a439f9c8c8039b69544dce6fc1735dca50ca4de4d5bbf27382",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-seg-large",
        "ae012d516cf1fedb21df93fb384debe15df68f29",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="bbb71fab0e669e4f31a38fbbc44eced73ba1217ea2e731565897b1b7620cddf1",
                size_bytes=144917628,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="76d1e45708f8f87d6d48d3033b20c08daae22dbda4c8a7c5491474468e86eca1",
                size_bytes=5778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="b15339bf32be68cf4aa1905e14d7755aaf20457aa8c33dc15b38e837fa41393b",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-seg-xlarge",
        "f8279a8b62d262ccea3d901485a71a84235c38ae",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="e719925256a05c3963c8d1bfc23b0d0c2b6f63661bbceaefc644d1a5c0e987bd",
                size_bytes=152527660,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="9943563658083d1f74f156b67f4513d7e77b5aaaa2fdd2862bef8f08a8c24db9",
                size_bytes=5778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="9de90ea395eb1435fbbc0adfc967dbf7dacc9aea41d6b9508b9d793280f52337",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-seg-xxlarge",
        "4a183fe0213deba48a862e16d9e8a69b176cf3df",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="8d3bc9de5bf7a8bed9e6aa6fc5b29446ae8c01b1ffa9236bb4160b078523ac49",
                size_bytes=154665780,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="6d9609968c55b7f590ac76343c73c6277e92b547a4f902b0e837fd5357971f6e",
                size_bytes=5778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="1621ebfaf0840cfb0c3e01910767c877f5f14cc89ac10a4272c8b35aa101e15a",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
)
"""Every checkpoint the ``rf_detr`` presets name."""
