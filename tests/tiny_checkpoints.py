from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch
from transformers import (
    ConvNextConfig,
    EomtConfig,
    EomtDinov3Config,
    EomtDinov3ForUniversalSegmentation,
    EomtForUniversalSegmentation,
    EomtImageProcessor,
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
    PreTrainedModel,
    RfDetrConfig,
    RfDetrDinov2Config,
    RfDetrForInstanceSegmentation,
    RfDetrImageProcessor,
    SegformerConfig,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    SwinConfig,
    UperNetConfig,
    UperNetForSemanticSegmentation,
)
from transformers.image_processing_utils import BaseImageProcessor

from segmentation.backends.mask_classification import MaskClassificationFamily
from segmentation.backends.pixel_classification import PixelClassificationFamily

type Family = MaskClassificationFamily | PixelClassificationFamily

INPUT_SIZE: int = 64
FIXED_SIZE: dict[str, int] = {"height": INPUT_SIZE, "width": INPUT_SIZE}
QUERY_COUNT: int = 12
WIDTH: int = 16
HEADS: int = 2
# The group norms of Mask2Former have 32 groups. A group of one channel turns the features of a blank image into zeros,
# whose rounding errors the layer norms after it blow up, so every group has two.
NORMALIZED_WIDTH: int = 64


def eomt(id2label: dict[int, str]) -> PreTrainedModel:
    return EomtForUniversalSegmentation(
        EomtConfig(
            hidden_size=WIDTH,
            num_hidden_layers=3,
            num_attention_heads=HEADS,
            image_size=INPUT_SIZE,
            patch_size=16,
            num_blocks=1,
            num_queries=QUERY_COUNT,
            num_upscale_blocks=1,
            id2label=id2label,
        )
    )


def eomt_dinov3(id2label: dict[int, str]) -> PreTrainedModel:
    return EomtDinov3ForUniversalSegmentation(
        EomtDinov3Config(
            hidden_size=WIDTH,
            intermediate_size=2 * WIDTH,
            num_hidden_layers=3,
            num_attention_heads=HEADS,
            image_size=INPUT_SIZE,
            patch_size=16,
            num_blocks=1,
            num_queries=QUERY_COUNT,
            num_upscale_blocks=1,
            id2label=id2label,
        )
    )


def mask2former(id2label: dict[int, str]) -> PreTrainedModel:
    backbone: SwinConfig = SwinConfig(
        image_size=INPUT_SIZE, embed_dim=WIDTH, depths=[1, 1, 1, 1], num_heads=[2, 2, 2, 2], window_size=2
    )
    backbone.out_features = ["stage1", "stage2", "stage3", "stage4"]
    return Mask2FormerForUniversalSegmentation(
        Mask2FormerConfig(
            backbone_config=backbone,
            feature_size=NORMALIZED_WIDTH,
            mask_feature_size=NORMALIZED_WIDTH,
            hidden_dim=NORMALIZED_WIDTH,
            encoder_feedforward_dim=WIDTH,
            dim_feedforward=WIDTH,
            encoder_layers=1,
            decoder_layers=2,
            num_attention_heads=HEADS,
            num_queries=QUERY_COUNT,
            id2label=id2label,
        )
    )


def rf_detr(id2label: dict[int, str]) -> PreTrainedModel:
    backbone: RfDetrDinov2Config = RfDetrDinov2Config(
        hidden_size=WIDTH,
        num_hidden_layers=2,
        num_attention_heads=HEADS,
        image_size=INPUT_SIZE,
        patch_size=8,
        num_windows=2,
    )
    backbone.out_indices = [1, 2]
    return RfDetrForInstanceSegmentation(
        RfDetrConfig(
            backbone_config=backbone,
            num_feature_levels=1,
            d_model=WIDTH,
            decoder_layers=1,
            decoder_ffn_dim=WIDTH,
            decoder_self_attention_heads=HEADS,
            decoder_cross_attention_heads=HEADS,
            decoder_n_points=2,
            num_queries=QUERY_COUNT,
            group_detr=2,
            id2label=id2label,
        )
    )


def segformer(id2label: dict[int, str]) -> PreTrainedModel:
    return SegformerForSemanticSegmentation(
        SegformerConfig(
            depths=[1, 1, 1, 1],
            hidden_sizes=[8, 8, 16, 16],
            num_attention_heads=[1, 1, 2, 2],
            decoder_hidden_size=WIDTH,
            id2label=id2label,
        )
    )


def upernet(id2label: dict[int, str]) -> PreTrainedModel:
    backbone: ConvNextConfig = ConvNextConfig(hidden_sizes=[8, 8, 16, 16], depths=[1, 1, 1, 1])
    backbone.out_features = ["stage1", "stage2", "stage3", "stage4"]
    return UperNetForSemanticSegmentation(
        UperNetConfig(
            backbone_config=backbone,
            hidden_size=WIDTH,
            auxiliary_in_channels=16,
            auxiliary_channels=8,
            id2label=id2label,
        )
    )


def build_model(family: Family, id2label: dict[int, str]) -> PreTrainedModel:
    match family:
        case MaskClassificationFamily.EOMT:
            return eomt(id2label)
        case MaskClassificationFamily.EOMT_DINOV3:
            return eomt_dinov3(id2label)
        case MaskClassificationFamily.MASK2FORMER:
            return mask2former(id2label)
        case MaskClassificationFamily.RF_DETR:
            return rf_detr(id2label)
        case PixelClassificationFamily.SEGFORMER:
            return segformer(id2label)
        case PixelClassificationFamily.UPERNET:
            return upernet(id2label)


def eomt_processor(*, is_split: bool) -> EomtImageProcessor:
    return EomtImageProcessor(
        # Real checkpoints that split images have no longest edge, which the annotation of the processor leaves out.
        size=cast(dict[str, int], {"shortest_edge": INPUT_SIZE, "longest_edge": None if is_split else INPUT_SIZE}),
        do_split_image=is_split,
        do_pad=not is_split,
    )


def build_processor(family: Family, *, is_split: bool) -> BaseImageProcessor:
    match family:
        case MaskClassificationFamily.EOMT | MaskClassificationFamily.EOMT_DINOV3:
            return eomt_processor(is_split=is_split)
        case MaskClassificationFamily.MASK2FORMER:
            return Mask2FormerImageProcessor(size=FIXED_SIZE)
        case MaskClassificationFamily.RF_DETR:
            return RfDetrImageProcessor(size=FIXED_SIZE)
        case PixelClassificationFamily.SEGFORMER | PixelClassificationFamily.UPERNET:
            return SegformerImageProcessor(size=FIXED_SIZE)


def save_checkpoint(family: Family, id2label: Mapping[int, str], directory: Path, *, is_split: bool = False) -> Path:
    """
    Save a tiny random checkpoint of a family, with its processor, in safetensors.
    """
    torch.manual_seed(0)
    build_model(family, dict(id2label)).save_pretrained(directory)
    build_processor(family, is_split=is_split).save_pretrained(directory)
    return directory
