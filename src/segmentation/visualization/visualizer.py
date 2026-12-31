from pathlib import Path
from typing import overload

import numpy as np
from array_type import Float64Array, Int64Array, UInt8Array
from image_drawing import (
    Canvas,
    ChannelOrder,
    Drawer,
    FreeTypeTextRasterizer,
    LabelPlateStyle,
    LabelStyle,
    MaskStyle,
    PillowDrawer,
)
from image_tools import ImageSize
from PIL import Image

from ..results import InstanceResult, PanopticResult, SemanticResult
from .regions import DrawnRegions
from .style import ColorMode, SegmentationStyle


class SegmentationVisualizer:
    """
    Draws the results of every segmenter over their image, sized relative to it so they look alike at any resolution.

    Every region is tinted and outlined, larger ones first, so small instances stay visible on large ones, and labeled
    at a pixel of its own near its center. All labels are drawn after all regions.
    """

    def __init__(self, style: SegmentationStyle | None = None, drawer: Drawer | None = None) -> None:
        """
        Create a visualizer.

        Parameters
        ----------
        style : SegmentationStyle | None, optional
            Appearance; None uses ``SegmentationStyle()``.
        drawer : image_drawing.Drawer | None, optional
            Rendering backend, e.g. ``DrawingBackend.OPENCV.create_drawer()``; None uses ``PillowDrawer()``.
        """
        self._style: SegmentationStyle = SegmentationStyle() if style is None else style
        self._drawer: Drawer = PillowDrawer() if drawer is None else drawer
        # The size and padding are given per image; the rasterizer keeps the font of every size it was asked for.
        self._label_style: LabelStyle = LabelStyle(
            rasterizer=FreeTypeTextRasterizer(
                font_path=None if self._style.font_path is None else Path(self._style.font_path),
                font_index=self._style.font_index,
            ),
            plate=LabelPlateStyle(opacity=self._style.plate_opacity),
            placement=self._style.label_placement,
        )

    @property
    def style(self) -> SegmentationStyle:
        """
        Appearance of the drawn regions.
        """
        return self._style

    @property
    def drawer(self) -> Drawer:
        """
        Rendering backend.
        """
        return self._drawer

    @overload
    def draw(
        self,
        image: Image.Image,
        result: SemanticResult | InstanceResult | PanopticResult,
        *,
        channel_order: None = None,
        is_in_place: bool = False,
    ) -> Image.Image: ...

    @overload
    def draw(
        self,
        image: UInt8Array,
        result: SemanticResult | InstanceResult | PanopticResult,
        *,
        channel_order: ChannelOrder,
        is_in_place: bool = False,
    ) -> UInt8Array: ...

    def draw(
        self,
        image: Image.Image | UInt8Array,
        result: SemanticResult | InstanceResult | PanopticResult,
        *,
        channel_order: ChannelOrder | None = None,
        is_in_place: bool = False,
    ) -> Image.Image | UInt8Array:
        """
        Draw a result on an image.

        Parameters
        ----------
        image : PIL.Image.Image | UInt8Array
            PIL image in mode ``RGB``, or ``uint8`` array of shape (H, W, 3), of the size the result refers to.
        result : SemanticResult | InstanceResult | PanopticResult
            Result of any segmenter for the image.
        channel_order : image_drawing.ChannelOrder | None, optional
            Channel order of an array image; required for arrays and not accepted for PIL images.
        is_in_place : bool, optional
            Whether to draw into ``image`` instead of returning a new image.

        Returns
        -------
        PIL.Image.Image | UInt8Array
            The drawing, of the kind of ``image``.

        Raises
        ------
        TypeError
            If ``image`` is neither a PIL image nor a ``uint8`` array.
        ValueError
            If ``channel_order`` is missing for an array or given for a PIL image, or the image size differs from
            ``result.image_size``.
        """
        if isinstance(image, Image.Image):
            if channel_order is not None:
                raise ValueError("channel_order applies to array images only; PIL images are RGB.")
            pil_canvas: Canvas[Image.Image] = Canvas.open(image, drawer=self._drawer, is_in_place=is_in_place)
            return self.draw_on(pil_canvas, result).render()
        if channel_order is None:
            raise ValueError("channel_order is required for array images.")
        array_canvas: Canvas[UInt8Array] = Canvas.open(
            image, channel_order=channel_order, drawer=self._drawer, is_in_place=is_in_place
        )
        return self.draw_on(array_canvas, result).render()

    def draw_on[ImageT](
        self, canvas: Canvas[ImageT], result: SemanticResult | InstanceResult | PanopticResult
    ) -> Canvas[ImageT]:
        """
        Draw a result on an open canvas, e.g. together with boxes or keypoints drawn by other code.

        Parameters
        ----------
        canvas : image_drawing.Canvas[ImageT]
            Canvas over the image the result refers to.
        result : SemanticResult | InstanceResult | PanopticResult
            Result of any segmenter for the image.

        Returns
        -------
        image_drawing.Canvas[ImageT]
            ``canvas``, for chaining.

        Raises
        ------
        ValueError
            If the canvas size differs from ``result.image_size``.
        """
        image_size: ImageSize = result.image_size
        if (canvas.width, canvas.height) != (image_size.width, image_size.height):
            raise ValueError(
                f"canvas size ({canvas.width}, {canvas.height}) differs from the result's image size "
                + f"({image_size.width}, {image_size.height})."
            )
        regions: DrawnRegions = DrawnRegions.from_result(result)
        areas: Int64Array = regions.areas()
        order: Int64Array = np.argsort(-areas, kind="stable").astype(np.int64)
        colors: UInt8Array = self._colors(regions.class_indices)
        canvas.draw_masks(
            regions.masks[order],
            MaskStyle(
                opacity=self._style.mask_opacity,
                outline_thickness=self._style.outline_width.image_pixels(canvas.width, canvas.height),
                is_overlap_blended=self._style.is_overlap_blended,
            ),
            colors=colors[order],
        )
        minimum_area: float = max(1.0, self._style.minimum_labeled_fraction * image_size.width * image_size.height)
        labeled: Int64Array = order[areas[order] >= minimum_area]
        self._draw_labels(canvas, regions, labeled, colors[labeled])
        return canvas

    def _draw_labels[ImageT](
        self,
        canvas: Canvas[ImageT],
        regions: DrawnRegions,
        rows: Int64Array,
        colors: UInt8Array,
    ) -> None:
        style: SegmentationStyle = self._style
        names: tuple[str, ...] = regions.class_set.labels()
        class_indices: list[int] = regions.class_indices[rows].tolist()
        texts: list[str] = style.label_format.texts(
            [names[index] for index in class_indices],
            None if regions.confidences is None else regions.confidences[rows],
        )
        if not any(texts):
            return
        anchors: Float64Array = regions.label_anchors(rows)
        width: int = canvas.width
        height: int = canvas.height
        padding: list[int] = [
            style.horizontal_padding.image_pixels(width, height),
            style.vertical_padding.image_pixels(width, height),
        ]
        canvas.draw_labels(
            texts,
            anchors,
            self._label_style,
            plate_colors=colors,
            text_colors=style.text_color.for_backgrounds(colors),
            # Regions come by descending area, so the smallest are placed first.
            priorities=np.arange(len(texts), dtype=np.float64),
            text_sizes=np.full(len(texts), style.font_size.image_pixels(width, height), dtype=np.int64),
            paddings=np.tile(np.array(padding, dtype=np.int64), (len(texts), 1)),
        )

    def _colors(self, class_indices: Int64Array) -> UInt8Array:
        style: SegmentationStyle = self._style
        match style.color_mode:
            case ColorMode.BY_CLASS:
                return style.palette.colors_of(class_indices)
            case ColorMode.BY_REGION:
                return style.palette.colors_of(np.arange(len(class_indices), dtype=np.int64))
            case ColorMode.SINGLE:
                single: UInt8Array = np.array(style.single_color.to_rgb_int.value, dtype=np.uint8)
                return np.tile(single, (len(class_indices), 1))
