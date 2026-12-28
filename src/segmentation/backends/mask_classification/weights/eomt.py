"""
EoMT checkpoints with a DINOv2 backbone, published by the Mobile Perception Systems Lab of Eindhoven University of
Technology (``model_zoo/dinov2.md`` of the EoMT repository), whose model cards declare ``license: mit``.

Backbone: DINOv2, under Apache-2.0, trained on LVD-142M (DINOv2 ``MODEL_CARD.md``), which holds all of ImageNet-22K as
is (DINOv2 paper, arXiv:2304.07193, Table 15), so ImageNet-21K is declared. The model zoo marks the ADE20K panoptic
models as pre-trained on COCO panoptic segmentation.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digest of
``model.safetensors`` is the Hub's LFS object id, those of the other files the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="tue-mps",
    origin=WorkOrigin(
        authors="Tommie Kerssies et al., Eindhoven University of Technology",
        project_url="https://github.com/tue-mps/eomt",
        paper_url="https://arxiv.org/abs/2503.19108",
    ),
    weights_license=License.MIT,
)

EOMT_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "coco_panoptic_eomt_small_640_2x",
        "10f5326794a8ce7e0e975791033ae1c13aec3767",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="516b0b23acace639cc27739593881dda1c0010b3bec06aae138b615717fb8855",
                size_bytes=95927796,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="de222958bcd41d63e57059ffb42bfedbe6dddc6f8ac61529af8558e86667d2cc",
                size_bytes=6426,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="8088c2597646d2a84effdfd11682ce70fd5e950c787fa86b4f4d9be706ddeef7",
                size_bytes=664,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "coco_panoptic_eomt_base_640_2x",
        "1ac497947a2410fdb05279c5907c5209af37b9f1",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="a218e385e5519f05c6d6fc8175f9dac132f4545682ed432be6285e9dc91e9461",
                size_bytes=374676836,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="be784caa1a53257c9211a836e6956514a57f04b171b8da1903e6e840731476e4",
                size_bytes=6427,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="8088c2597646d2a84effdfd11682ce70fd5e950c787fa86b4f4d9be706ddeef7",
                size_bytes=664,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "coco_panoptic_eomt_large_640",
        "dcd130bed9b1ebda7041fd660fddb16f905b9c3b",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="fcb440699a5eae1d21d4aa16c9f9b586635d9d572d879653d4ecda49ed28dc67",
                size_bytes=1266829336,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="0b1def7140606b1ac78ae5505df6c16ae31c50c5aac9b2d65367914546ab13e5",
                size_bytes=6428,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="8088c2597646d2a84effdfd11682ce70fd5e950c787fa86b4f4d9be706ddeef7",
                size_bytes=664,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "coco_panoptic_eomt_large_1280",
        "d1bb11420d0d054623ffb2b6899ff0430e4cc655",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="76eef9adae3b5d8490324f427d454cd91eb6e86c5f034cbc59b437b8396b7af4",
                size_bytes=1286490152,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="110f4a5734ecb8f332c022957809ba8b8eab40c932ed95ca73f6d5b1591d7491",
                size_bytes=6429,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e3b9242c3206910548fdfca8c1ba2c04b5a23f9cabc1248611a124146f64ddd",
                size_bytes=666,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "coco_instance_eomt_large_640",
        "a43666870d47a7010bfea2c4554f7ca829714558",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="e8fa9bee24c6a8b41bc98ec3097aa0ab0f758142c57b6a35e5172da62bcc6115",
                size_bytes=1266611816,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8375be61c05562fdd6eae916a78d60d22e5c6fd6524301faa4d226774499e277",
                size_bytes=4006,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="8088c2597646d2a84effdfd11682ce70fd5e950c787fa86b4f4d9be706ddeef7",
                size_bytes=664,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "coco_instance_eomt_large_1280",
        "057a34b54f9f1cf5395de72edaeaefca43e66494",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="7e405469a7c2e91d064eaad714249febb3cb33c77bab0f90501ac8d66e072b21",
                size_bytes=1286272632,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="71aaefe491e2b87293d39de1969e0c2a70795f3818d95fc2aecb6c1d7a88fd6f",
                size_bytes=4007,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e3b9242c3206910548fdfca8c1ba2c04b5a23f9cabc1248611a124146f64ddd",
                size_bytes=666,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "ade20k_panoptic_eomt_large_640",
        "4d0ace83675d88497d6c4a10e17a0f46047685a5",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="d9daa279ddac0ae66d87decce5c58d575d4e11aaf4b19697ae298fa7136d18ae",
                size_bytes=1266899104,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8df07a7b901993508f8afbdfc55efb3798303c25a6d62b4a5c585f0ea5cac950",
                size_bytes=6778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="8088c2597646d2a84effdfd11682ce70fd5e950c787fa86b4f4d9be706ddeef7",
                size_bytes=664,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "ade20k_panoptic_eomt_large_1280",
        "6ffa3eea77f099f26d0541a86c7920d24cc743e6",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="3be898368cc0ce60bdfb2eba861e7281155b4c275dd6ac224cf9deffc2286929",
                size_bytes=1286559920,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="67d3ebc59e422daae1a75b5ad2c4b1a1b2ce821f782693791ac706fc15658898",
                size_bytes=6779,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e3b9242c3206910548fdfca8c1ba2c04b5a23f9cabc1248611a124146f64ddd",
                size_bytes=666,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.COCO, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "ade20k_semantic_eomt_large_512",
        "aeb262f5a0bc609236d27f1277c3173ce57aeb27",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="715f374b2bc9f2329caa99c9c3d425dcb072f2d0751a960534b4bfd35fe5930c",
                size_bytes=1264130192,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="5b11b6c2cc74bfbe1c31871e107d90cf161015818a1bc96dc4db5f1f003e55af",
                size_bytes=6778,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="5226f24bf3f64a9ca7687e6a7cd7304244b7857fbab6b4654aa1074a6a5f6597",
                size_bytes=665,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "cityscapes_semantic_eomt_large_1024",
        "8d6b6d1a3f7b50d441afd7d247c2ed10db186e8f",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="c265da9a74f58f5c3f4826d23ca4ca78beac0b106cca5842beca61580de5b782",
                size_bytes=1276175488,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="7f4aa94fa4e43c0dbd79a5420edb511120aef62bd82bfbcbcece79948286a650",
                size_bytes=1575,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="97e2fbf7f0bdba2cfc90251c5133bae9c27ddc9c4410509f40670be2332854e7",
                size_bytes=666,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.CITYSCAPES),
    ),
)
"""Every checkpoint the ``eomt`` presets name."""
