"""
The SegFormer checkpoint of NVIDIA with safetensors weights; the larger ones are published as pickles only.

The model card says ``license: other`` and refers to the license of the SegFormer repository, which permits use for
research or evaluation only. Backbone: MiT-B0, trained on ImageNet-1K (SegFormer paper).

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digest of
``model.safetensors`` is the Hub's LFS object id, those of the other files the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

from .licenses import SEGFORMER_LICENSE

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="nvidia",
    origin=WorkOrigin(
        authors="Enze Xie et al., NVIDIA",
        project_url="https://github.com/NVlabs/SegFormer",
        paper_url="https://arxiv.org/abs/2105.15203",
    ),
    weights_license=SEGFORMER_LICENSE,
)

SEGFORMER_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "segformer-b0-finetuned-ade-512-512",
        "489d5cd81a0b59fab9b7ea758d3548ebe99677da",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
                size_bytes=15036944,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                size_bytes=6884,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="8039d1d210abaa7117ad78e58cdfd6141a2ec72c03dae891b3cd76737e422c6c",
                size_bytes=271,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.ADE20K),
    ),
)
"""Every checkpoint the ``segformer`` presets name."""
