"""
UPerNet checkpoints of OpenMMLab's MMSegmentation with a ConvNeXt or Swin Transformer backbone, those with safetensors
weights. The model cards declare ``license: mit``; MMSegmentation itself is under Apache-2.0.

Which backbone was trained on what is in the names of the MMSegmentation files the conversion scripts of
``transformers`` read: ImageNet-1K for ``swin-small``, ImageNet-22K for ``swin-base`` and ``swin-large``; both ConvNeXt
files are the 512x512 ones, which ``configs/convnext`` trains from ImageNet-1K.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digest of
``model.safetensors`` is the Hub's LFS object id, those of the other files the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="openmmlab",
    origin=WorkOrigin(
        authors="MMSegmentation Contributors, OpenMMLab",
        project_url="https://github.com/open-mmlab/mmsegmentation",
        paper_url="https://arxiv.org/abs/1807.10221",
    ),
    weights_license=License.MIT,
)

UPERNET_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "upernet-convnext-tiny",
        "876ffc56b819a829448f7e81e9f8606deef6fb65",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="cd55b1d36c6602d34f8cd300d7f788ea0fa5c3ed928e9ac98f353ecb31c7fa1d",
                size_bytes=241053050,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="c7f6a85a6b69d57f363505d5019e0e34f8d7e272f238d3fc88b2fde202b0d279",
                size_bytes=8755,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="6073ac6a37530ed2a19443d6a748f5579887b3ae48f6730073954b0b38cf3fd6",
                size_bytes=372,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "upernet-convnext-base",
        "13a9c410ff779f25236a8d24802d2742e4694e9c",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="f6df328bee3434ec3ed0ea14dc2288290e641173423c05682f2b923f9f2bb8cb",
                size_bytes=488514240,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="e08957c1ce488bf54771f7f96aff15cf96bd42aee27b888034c4cbc5817c61aa",
                size_bytes=8758,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="6073ac6a37530ed2a19443d6a748f5579887b3ae48f6730073954b0b38cf3fd6",
                size_bytes=372,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "upernet-swin-small",
        "bbf0728d41ee1595c6add925c233c5780a26c126",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="620de4e53ccb835208633c95b22f9bc4b3fc8fd9aa36d187e668759844fe71ef",
                size_bytes=325619552,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="ca7f535afd4f814b5cc2482e2028d09846ef1e35bf2d43f526988bac42ed1254",
                size_bytes=8978,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="6073ac6a37530ed2a19443d6a748f5579887b3ae48f6730073954b0b38cf3fd6",
                size_bytes=372,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "upernet-swin-base",
        "63132e0cf4110ee97fad17fd6e0dd203737414da",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="8f82b8621994c5dd6d3b4d89477a62aa8902220c4b12d778745ebac68fcc0bb7",
                size_bytes=489761632,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="c47491f3e4fd88feb6e1e54167c129492c20887f0dc9301ed5e723a0c17142d4",
                size_bytes=8981,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="6073ac6a37530ed2a19443d6a748f5579887b3ae48f6730073954b0b38cf3fd6",
                size_bytes=372,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.ADE20K),
    ),
    _WEIGHTS_FACTORY.weights(
        "upernet-swin-large",
        "e7abf954755276353891cc5991c3b047fbb6e646",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="9687e932e51bf0de07fa212038a569b533dfa3b56b4f20f2e0e3110818409618",
                size_bytes=939953442,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="26aebe3c6c593d1eaae980638ca0a00a3350f5b07bfebfc1ed97a7b2e5da5710",
                size_bytes=8982,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="6073ac6a37530ed2a19443d6a748f5579887b3ae48f6730073954b0b38cf3fd6",
                size_bytes=372,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.ADE20K),
    ),
)
"""Every checkpoint the ``upernet`` presets name."""
