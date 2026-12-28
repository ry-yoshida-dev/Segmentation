"""
EoMT checkpoints with a DINOv3 backbone, published by the Mobile Perception Systems Lab of Eindhoven University of
Technology (``model_zoo/dinov3.md`` of the EoMT repository), whose model cards declare ``license: mit``.

The checkpoints hold fine-tuned DINOv3 weights, and the DINOv3 License says that derivative works of its materials are
subject to it, so both licenses are declared. The DINOv3 paper (arXiv:2508.10104) mixes ImageNet-1K, ImageNet-22K and
Mapillary Street-level Sequences into the web images it trains on; ``DatasetTerms`` does not define the terms of the
last.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digest of
``model.safetensors`` is the Hub's LFS object id, those of the other files the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

from .licenses import DINOV3_LICENSE

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="tue-mps",
    origin=WorkOrigin(
        authors="Tommie Kerssies et al., Eindhoven University of Technology",
        project_url="https://github.com/tue-mps/eomt",
        paper_url="https://arxiv.org/abs/2503.19108",
    ),
    weights_license=LicenseCombination(parts=(License.MIT, DINOV3_LICENSE)),
)

EOMT_DINOV3_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-coco-panoptic-small-640",
        "602edaa2839daf6cb3de3ad46c176098c3be9090",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="1fed3231445cce739e368c1828f49215459ca33ba56b6712d48e3058274c5d6f",
                size_bytes=93450628,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8baa79f9cc2d41a4e01f575efb97b0aad1353ce955c9e95b7da4c8f61f1034d3",
                size_bytes=6703,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ce1554014d6dcea56b2f352e564275c9ec4a07c5efee704742fe3ed128550e2e",
                size_bytes=436,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-coco-panoptic-base-640",
        "589ed003c94fc387d0daae28f12e9e01fc846332",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="79ead6a351e9bd10ef113e61061ca75ae8ffde4dce7b06d6d0c372762e4bbebd",
                size_bytes=369723620,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="ac39b11507830a9c802cfc8192a1d443ed978f8dd53535d37be60ab029701baa",
                size_bytes=6704,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ce1554014d6dcea56b2f352e564275c9ec4a07c5efee704742fe3ed128550e2e",
                size_bytes=436,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-coco-panoptic-large-640",
        "e8c0564219d89c9000add20d89d052d9f7464236",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="0b1885c207b736499039974a12b83a3451b548bc8e6a17725a34d8d9a11a84d2",
                size_bytes=1260175224,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="9de24292a800240aa2d7669060c1bf53e01e1fc613b1265a211f775b67da1f1d",
                size_bytes=6705,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ce1554014d6dcea56b2f352e564275c9ec4a07c5efee704742fe3ed128550e2e",
                size_bytes=436,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-coco-panoptic-large-1280",
        "9210af1d3e67cd9b74ea39cf168ff33b0ff1bcef",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="32ee4e4a16f1d6cd6d729cfa2ce2520e54d88ef4d6864e165f11137ae4954d1c",
                size_bytes=1260175224,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="ccb3775b8048661a6e4023ddfbdd5bad5bd1b5cbcdf16adf438df63749ca74bd",
                size_bytes=6706,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="da8088a18f406dbd7fbf457056f8649a73c406cf2e813cb74312f886d2f739f0",
                size_bytes=438,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-coco-instance-large-640",
        "194260c9bf409f68305422f67bdb59de573d3191",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="b364605cf0c61d3ce4199f436cf1f2b941fcc3afbf83f6b145b756e58e928a1a",
                size_bytes=1259957712,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="cd4c5751a32162bc70ef512907211c5e07add0af1754e8b7e42f5388dad6ad4d",
                size_bytes=4283,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ce1554014d6dcea56b2f352e564275c9ec4a07c5efee704742fe3ed128550e2e",
                size_bytes=436,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-coco-instance-large-1280",
        "10f6b05939f38a805eb716183431e7768fef71d4",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="b9736b360e101ddef4accef82f2df3d9af27f7bd87ce8f05a53e6d5d65a49589",
                size_bytes=1259957712,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="6a44416fde0b657dd2733baf7a24f35999d6cf2c562da7d9fa23914328d2ecc5",
                size_bytes=4284,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="da8088a18f406dbd7fbf457056f8649a73c406cf2e813cb74312f886d2f739f0",
                size_bytes=438,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "eomt-dinov3-ade-semantic-large-512",
        "1d1f172700ab69371df7afe778fe133fff7dd521",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="319c72ee001fad0f81876fab96ae7148d13c259cd433a7326746e85e6b89d482",
                size_bytes=1259835392,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="a061170347144a5a1e7877e583ef55996bd57fbc847c33bddec6db59a54aa1a3",
                size_bytes=7055,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="be5f3d25719af18dedd4e2807831da5f075587823cfe196c7045283ccd08b19f",
                size_bytes=436,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.ADE20K),
    ),
)
"""Every checkpoint the ``eomt_dinov3`` presets name."""
