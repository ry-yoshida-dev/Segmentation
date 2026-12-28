from dataclasses import dataclass, field
from pathlib import Path

from color import CategoricalPalette, PalettePreset, TextColorChooser
from color.container import Hex
from image_drawing import (
    HorizontalAlignment,
    LabelOverlapAvoidance,
    LabelPlacement,
    ScaledLength,
    VerticalAlignment,
)

from .color_mode import ColorMode
from .label_format import LabelFormat


@dataclass(frozen=True)
class SegmentationStyle:
    """
    Appearance of drawn segmentations, independent of the image resolution.

    Outline width, font size and label padding are ratios of a reference length (the image diagonal by default) clamped
    to legible pixel ranges, so one style gives the same look on a thumbnail and on a 4K frame. Every field maps
    one-to-one onto a key of a configuration section, with colors written as ``{value: '#rrggbb'}``.

    Attributes
    ----------
    mask_opacity : float
        Weight of the tint of the regions in ``[0, 1]``; 0 draws outlines only.
    outline_width : image_drawing.ScaledLength
        Width of the outlines of the regions; 0 pixels draws none.
    is_overlap_blended : bool
        Whether every instance covering a pixel tints it. Otherwise only the smallest one does.
    color_mode : ColorMode
        What decides each region's color.
    palette : color.CategoricalPalette
        Colors of the ``BY_CLASS`` and ``BY_REGION`` modes.
    single_color : color.container.Hex
        Color of every region in the ``SINGLE`` mode.
    label_format : LabelFormat
        Parts of the label text; hiding every part draws no labels.
    minimum_labeled_fraction : float
        Smallest share of the image a region needs to get a label, in ``[0, 1]``.
    label_placement : image_drawing.LabelPlacement
        Position of a label relative to a pixel near the center of its region, and how labels avoid each other; those of
        smaller regions get the better positions.
    font_size : image_drawing.ScaledLength
        Font size (em height) of the labels.
    horizontal_padding : image_drawing.ScaledLength
        Space between the text and the left and right plate edges.
    vertical_padding : image_drawing.ScaledLength
        Space between the text and the top and bottom plate edges.
    text_color : color.TextColorChooser
        Dark and light text colors, chosen per plate by contrast.
    font_path : str | None
        TrueType or OpenType font of the labels, or None for Pillow's bundled font, which has no CJK glyphs.
    font_index : int
        Face to load from a font collection such as a ``.ttc`` file.
    plate_opacity : float
        Weight of the label plates in ``[0, 1]``; 0 draws text without plates.

    Raises
    ------
    ValueError
        If an opacity or ``minimum_labeled_fraction`` is outside ``[0, 1]``, ``font_index`` is negative, or a size is a
        ratio of a box, which regions do not have.
    FileNotFoundError
        If ``font_path`` does not exist.
    """

    mask_opacity: float = 0.5
    outline_width: ScaledLength = ScaledLength(ratio=0.0012, minimum=1)
    is_overlap_blended: bool = False
    color_mode: ColorMode = ColorMode.BY_CLASS
    palette: CategoricalPalette = field(default_factory=lambda: CategoricalPalette.from_preset(PalettePreset.VIVID))
    single_color: Hex = Hex(value="#00c2ff")
    label_format: LabelFormat = LabelFormat()
    minimum_labeled_fraction: float = 0.0
    label_placement: LabelPlacement = LabelPlacement(
        horizontal=HorizontalAlignment.LEFT,
        vertical=VerticalAlignment.BOTTOM,
        avoidance=LabelOverlapAvoidance.GREEDY,
    )
    font_size: ScaledLength = ScaledLength(ratio=0.0105, minimum=12)
    horizontal_padding: ScaledLength = ScaledLength(ratio=0.003, minimum=3)
    vertical_padding: ScaledLength = ScaledLength(ratio=0.0012, minimum=1)
    text_color: TextColorChooser = TextColorChooser()
    font_path: str | None = None
    font_index: int = 0
    plate_opacity: float = 1.0

    def __post_init__(self) -> None:
        fractions: tuple[float, ...] = (self.mask_opacity, self.plate_opacity, self.minimum_labeled_fraction)
        if not all(0.0 <= fraction <= 1.0 for fraction in fractions):
            raise ValueError(
                f"mask_opacity, plate_opacity and minimum_labeled_fraction must be in [0, 1]. got {fractions}"
            )
        sizes: tuple[ScaledLength, ...] = (
            self.outline_width,
            self.font_size,
            self.horizontal_padding,
            self.vertical_padding,
        )
        if any(size.reference.is_per_box for size in sizes):
            raise ValueError("sizes must be ratios of a length of the image, since regions have no boxes.")
        if self.font_index < 0:
            raise ValueError(f"font_index must not be negative. got {self.font_index}")
        if self.font_path is not None and not Path(self.font_path).is_file():
            raise FileNotFoundError(f"font file not found: {self.font_path}")
