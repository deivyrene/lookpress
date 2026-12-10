"""Output profiles: declarative description of what a finished asset must look like."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from lookpress.core.domain.layout import Box


class ImageFormat(StrEnum):
    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"


class Transparency(StrEnum):
    REQUIRED = "required"
    FORBIDDEN = "forbidden"
    OPTIONAL = "optional"


_ALPHA_FORMATS = {ImageFormat.PNG, ImageFormat.WEBP}
_MIN_PRODUCT_SHARE = 0.2  # the product zone keeps at least this share of each canvas side

_Fraction = Field(default=0.0, ge=0.0, le=0.45)


class SafeArea(BaseModel):
    """Margins (canvas fractions) kept free of important content, e.g. under the Instagram UI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top: float = _Fraction
    right: float = _Fraction
    bottom: float = _Fraction
    left: float = _Fraction

    @model_validator(mode="after")
    def _leaves_room(self) -> Self:
        if self.left + self.right > 1 - _MIN_PRODUCT_SHARE or self.top + self.bottom > 1 - _MIN_PRODUCT_SHARE:
            raise ValueError("safe area margins leave no room for content")
        return self


class WebLayout(BaseModel):
    """Where the product and the text overlay go on a web/social canvas.

    The safe area is split in two: an overlay zone on one side (headline, price, CTA) and the
    product zone with the rest, so text never covers the product's print.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    background: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    safe_area: SafeArea = SafeArea()
    product_padding: float = Field(default=0.04, ge=0.0, le=0.3)
    overlay_side: Literal["top", "bottom", "left", "right"] | None = None
    overlay_fraction: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _product_keeps_room(self) -> Self:
        if self.overlay_side is not None and self.overlay_fraction > 1 - _MIN_PRODUCT_SHARE:
            raise ValueError("overlay zone leaves no room for the product")
        return self

    def safe_box(self) -> Box:
        a = self.safe_area
        return Box(a.left, a.top, 1 - a.right, 1 - a.bottom)

    def overlay_box(self) -> Box | None:
        if self.overlay_side is None or self.overlay_fraction <= 0:
            return None
        return self._split()[0]

    def product_box(self, *, reserve_overlay: bool = True) -> Box:
        """Product zone; with `reserve_overlay=False` (no text to show) it takes the whole safe area."""
        zone = self._split()[1] if reserve_overlay and self.overlay_box() else self.safe_box()
        pad_x, pad_y = zone.width * self.product_padding, zone.height * self.product_padding
        return Box(zone.left + pad_x, zone.top + pad_y, zone.right - pad_x, zone.bottom - pad_y)

    def _split(self) -> tuple[Box, Box]:
        s, f = self.safe_box(), self.overlay_fraction
        if self.overlay_side == "top":
            cut = s.top + s.height * f
            return Box(s.left, s.top, s.right, cut), Box(s.left, cut, s.right, s.bottom)
        if self.overlay_side == "bottom":
            cut = s.bottom - s.height * f
            return Box(s.left, cut, s.right, s.bottom), Box(s.left, s.top, s.right, cut)
        if self.overlay_side == "left":
            cut = s.left + s.width * f
            return Box(s.left, s.top, cut, s.bottom), Box(cut, s.top, s.right, s.bottom)
        cut = s.right - s.width * f
        return Box(cut, s.top, s.right, s.bottom), Box(s.left, s.top, cut, s.bottom)


class OutputProfile(BaseModel):
    """A product or channel target (DTF, sublimation, IG post...). New targets are new YAML files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str
    module: Literal["printing", "web_media"]
    description: str = ""
    width_px: PositiveInt | None = None
    height_px: PositiveInt | None = None
    dpi: PositiveInt
    format: ImageFormat
    color_mode: Literal["RGB", "RGBA"] = "RGBA"
    transparency: Transparency
    aspect_ratio: str | None = Field(default=None, pattern=r"^\d+:\d+$")
    min_long_side_px: PositiveInt | None = None
    prompt_rules: list[str] = Field(default_factory=list)
    prompt_suffix: str = ""
    post_process: list[str] = Field(default_factory=list)
    mockup: str | None = None
    layout: WebLayout | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.transparency is Transparency.REQUIRED:
            if self.format not in _ALPHA_FORMATS:
                raise ValueError(f"transparency required but format {self.format} has no alpha channel")
            if self.color_mode != "RGBA":
                raise ValueError("transparency required needs color_mode RGBA")
        if self.transparency is Transparency.FORBIDDEN and self.color_mode == "RGBA":
            raise ValueError("transparency forbidden needs color_mode RGB")
        return self

    @property
    def long_side_px(self) -> int | None:
        sides = [s for s in (self.width_px, self.height_px) if s is not None]
        return max(sides) if sides else self.min_long_side_px
