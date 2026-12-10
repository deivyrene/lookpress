"""One base image -> every web/social format, without ever cropping the product.

The base is placed whole inside each profile's product zone (`WebLayout.product_box`); the rest
of the canvas is filled by a strategy:

- `solid`: the profile background or a brand color (default). Cut-outs always use it, with a
  soft shadow.
- `crop`: cover the product zone by cropping the photo to its aspect (around the `subject` when
  given, never cutting it). Falls back to `blur` when the crop would drop too much of the photo.
- `blur`: a blurred, softened copy of the photo itself (opaque photos only).
- `outpaint`: an AI editor extends the scene into the margins (optional, paid). It is asked for
  the format's (nearest supported) aspect ratio; the canvas is padded to that ratio first, so the
  original placement maps exactly onto the AI output, and the original pixels are pasted back
  over it afterwards, so the product cannot be altered.

A `subject` box enables a smart crop: the photo is trimmed around the subject towards the
product zone's aspect ratio, never cutting the subject itself. Every output is exported as an
opaque sRGB file and validated against its profile.
"""

import asyncio
import io
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

import numpy as np
from PIL import Image, ImageColor, ImageFilter

from lookpress.core.application.edit_from_photo import (
    NO_INVENTED_BRANDING_CLAUSE,
    PRESERVE_PRODUCT_CLAUSE,
)
from lookpress.core.domain import BrandKit, OutputProfile, WebLayout
from lookpress.core.domain.generation import nearest_supported_aspect_ratio
from lookpress.core.domain.layout import Box
from lookpress.core.ports import CostLedger, ImageEditor
from lookpress.printing.prepare_for_print import (
    ValidationReport,
    resize_cover,
    validate_against_profile,
)
from lookpress.web_media.compose_overlay import OverlayContent, compose_overlay
from lookpress.web_media.export import MEDIA_TYPES, export_web, to_srgb
from lookpress.web_media.film_grain import add_film_grain
from lookpress.web_media.product_shot import composite_product, fit_inside, trim_to_content

SUBJECT_MARGIN = 0.1  # extra room kept around the subject by the smart crop (share of its size)
BLUR_DOWNSCALE = 8
BLUR_RADIUS = 6
BLUR_TINT = 0.25  # how much of the solid background is blended into the blurred fill
MAX_COVER_CROP = 0.2  # `crop` may drop at most this share of the photo's width or height
# Without overlay text, social formats place the product at the optical center: a touch above
# the geometric middle of the free vertical space (0.5 would be exactly centered).
OPTICAL_CENTER_BIAS = 0.45

OUTPAINT_INSTRUCTION = (
    "Extend this photo into the plain flat margins around it with a natural, seamless "
    "continuation of the same scene, light and perspective. Keep the existing central photo "
    "exactly unchanged. "
)


class FillStrategy(StrEnum):
    SOLID = "solid"
    BLUR = "blur"
    CROP = "crop"
    OUTPAINT = "outpaint"


@dataclass(frozen=True)
class RenderedFormat:
    image: Image.Image
    placed: tuple[int, int, int, int]  # where the base landed, in canvas pixels
    strategy: FillStrategy
    is_cutout: bool


@dataclass(frozen=True)
class WebAsset:
    profile_id: str
    data: bytes = field(repr=False)
    media_type: str
    width: int
    height: int
    report: ValidationReport
    strategy: str
    overlay_applied: bool
    cost_usd: float
    latency_s: float
    warnings: list[str] = field(default_factory=list)
    output_id: str = ""  # set when one profile yields several outputs (e.g. one per on-model pose)
    pose: str | None = None  # the on-model pose id of an on-model output

    @property
    def key(self) -> str:
        """Unique id of this output within a set: the output id, else the profile id."""
        return self.output_id or self.profile_id


def smart_crop_window(
    size: tuple[int, int],
    subject: Box,
    target_aspect: float,
    *,
    margin: float = SUBJECT_MARGIN,
    min_size: tuple[int, int] = (0, 0),
) -> tuple[int, int, int, int]:
    """Smallest window around `subject` (plus margin) with `target_aspect` (w/h), in pixels.

    The window always contains the whole subject and stays inside the image; when the image
    cannot provide the aspect around the subject, the aspect gives way (never the subject).
    `min_size` keeps the window from zooming in beyond the output resolution.
    """
    width, height = size
    sl, st, sr, sb = subject.to_pixels(width, height)
    pad_x, pad_y = (sr - sl) * margin, (sb - st) * margin
    sl, sr = max(0.0, sl - pad_x), min(float(width), sr + pad_x)
    st, sb = max(0.0, st - pad_y), min(float(height), sb + pad_y)
    need_w, need_h = sr - sl, sb - st

    h = max(need_h, need_w / target_aspect, min_size[1], min_size[0] / target_aspect)
    w = h * target_aspect
    if w > width:
        w, h = float(width), max(need_h, width / target_aspect)
    if h > height:
        h, w = float(height), min(float(width), max(need_w, height * target_aspect))

    cx, cy = (sl + sr) / 2, (st + sb) / 2
    left = min(max(0.0, cx - w / 2), width - w)
    top = min(max(0.0, cy - h / 2), height - h)
    return round(left), round(top), round(left + w), round(top + h)


def render_format(
    base: Image.Image,
    profile: OutputProfile,
    *,
    fill: FillStrategy | str = FillStrategy.SOLID,
    subject: Box | None = None,
    background: str | None = None,
    reserve_overlay: bool = True,
) -> RenderedFormat:
    """Place `base` whole in the profile's product zone and fill the canvas (solid or blur).

    With `reserve_overlay=False` (no text will be composed) a profile's text band is not kept
    empty: the product uses the whole safe area at its optical center.
    `outpaint` is rendered here as solid; the AI pass happens in `adapt_formats`.
    """
    fill = FillStrategy(fill)
    layout = profile.layout or WebLayout()
    size = (profile.width_px or base.width, profile.height_px or base.height)
    color = ImageColor.getrgb(background or layout.background)[:3]
    box = layout.product_box(reserve_overlay=reserve_overlay)
    left, top, right, bottom = box.to_pixels(*size)
    freed = not reserve_overlay and layout.overlay_box() is not None
    bias = OPTICAL_CENTER_BIAS if freed else 0.5

    if _is_cutout(base):
        product = trim_to_content(base.convert("RGBA"))
        canvas = composite_product(product, size, box, background=color, shadow=True, vertical_bias=bias)
        fitted = fit_inside(product, right - left, bottom - top)
        placed = _placed(fitted.size, (left, top, right, bottom), bias)
        return RenderedFormat(canvas, placed, FillStrategy.SOLID, is_cutout=True)

    photo = base.convert("RGB")
    aspect = (right - left) / (bottom - top)
    if fill is FillStrategy.CROP:
        window = _cover_window(photo.size, aspect, subject)
        if window is None:
            fill = FillStrategy.BLUR
        else:
            photo, subject = photo.crop(window), None
    if subject is not None:
        photo = photo.crop(
            smart_crop_window(photo.size, subject, aspect, min_size=(right - left, bottom - top))
        )
    fitted = fit_inside(photo, right - left, bottom - top)
    blurred = fill in (FillStrategy.BLUR, FillStrategy.CROP)  # crop: hides rounding slivers
    canvas = _blurred_fill(photo, size, color) if blurred else Image.new("RGB", size, color)
    placed = _placed(fitted.size, (left, top, right, bottom), bias)
    canvas.paste(fitted, placed[:2])
    return RenderedFormat(canvas, placed, fill, is_cutout=False)


async def adapt_formats(
    base: bytes,
    profiles: Sequence[OutputProfile],
    *,
    fill: FillStrategy | str = FillStrategy.SOLID,
    subject: Box | None = None,
    background: str | None = None,
    overlay: OverlayContent | None = None,
    brand_kit: BrandKit | None = None,
    editor: ImageEditor | None = None,
    editor_model: str | None = None,
    ledger: CostLedger | None = None,
    film_grain: bool = False,
) -> list[WebAsset]:
    """Render, overlay (where the profile has an overlay zone), export and validate each profile.

    `film_grain` adds subtle grain to the final sRGB canvas, at the output size, right before export.
    """
    if overlay is not None and brand_kit is None:
        raise ValueError("an overlay needs a brand kit")
    fill = FillStrategy(fill)
    source = Image.open(io.BytesIO(base))
    source.load()
    # Convert at ingest: the canvases built below are new images that would drop the ICC profile.
    source = to_srgb(source)
    overlay, overlay_warning = _drawable_overlay(overlay, brand_kit)

    assets = []
    for profile in profiles:
        started = time.perf_counter()
        warnings: list[str] = []
        if overlay_warning and _has_overlay_zone(profile):
            warnings.append(overlay_warning)
        wanted = fill
        if wanted is FillStrategy.OUTPAINT and editor is None:
            warnings.append("outpaint skipped: no image editor configured; used a blurred fill")
            wanted = FillStrategy.BLUR
        text = overlay is not None and brand_kit is not None and _has_overlay_zone(profile)
        # Pillow work is CPU-bound: run it off the event loop so the UI stays responsive.
        rendered = await asyncio.to_thread(
            render_format,
            source,
            profile,
            fill=wanted,
            subject=subject,
            background=background,
            reserve_overlay=text,
        )
        canvas, strategy, cost = rendered.image, rendered.strategy, 0.0
        if rendered.is_cutout and fill is not FillStrategy.SOLID:
            warnings.append(
                f"{fill.value} needs an opaque photo; the cut-out was placed on a solid background"
            )
        elif wanted is FillStrategy.CROP and strategy is not FillStrategy.CROP:
            warnings.append(
                f"the image is too far from the {profile.aspect_ratio or 'target'} aspect ratio to "
                "crop without losing the product or much of the scene; blurred bands were used"
            )
        elif wanted is FillStrategy.OUTPAINT and editor is not None:
            canvas, cost = await _outpaint(rendered, profile, editor, editor_model, ledger)
            strategy = FillStrategy.OUTPAINT

        applied = text
        drawn = overlay if text else None
        data, report = await asyncio.to_thread(_finish, canvas, profile, drawn, brand_kit, film_grain)
        assets.append(
            WebAsset(
                profile_id=profile.id,
                data=data,
                media_type=MEDIA_TYPES[profile.format.value],
                width=report.width,
                height=report.height,
                report=report,
                strategy=strategy.value,
                overlay_applied=applied,
                cost_usd=cost,
                latency_s=time.perf_counter() - started,
                warnings=warnings,
            )
        )
    return assets


def _finish(
    canvas: Image.Image,
    profile: OutputProfile,
    overlay: OverlayContent | None,
    brand_kit: BrandKit | None,
    film_grain: bool = False,
) -> tuple[bytes, ValidationReport]:
    """Compose the overlay (when given), add the grain (when asked), export and validate."""
    if overlay is not None:
        assert brand_kit is not None
        canvas = compose_overlay(canvas, overlay, profile, brand_kit)
    if film_grain:
        canvas = add_film_grain(to_srgb(canvas))
    data = export_web(canvas, profile)
    return data, validate_against_profile(data, profile)


def _drawable_overlay(
    overlay: OverlayContent | None, brand_kit: BrandKit | None
) -> tuple[OverlayContent | None, str | None]:
    """The overlay that will actually be drawn (None when nothing would be), plus a warning.

    A requested logo whose file is missing is dropped with a warning instead of failing the set;
    without text left, no overlay band is reserved at all.
    """
    if overlay is None or brand_kit is None or not overlay.show_logo:
        return overlay, None
    logo = brand_kit.logo_path
    if logo is not None and logo.is_file():
        return overlay, None
    overlay = replace(overlay, show_logo=False)
    if not overlay.has_text:
        return None, f"brand logo not found ({logo or 'none set'}): no overlay was added"
    return overlay, f"brand logo not found ({logo or 'none set'}): rendered without the logo"


async def _outpaint(
    rendered: RenderedFormat,
    profile: OutputProfile,
    editor: ImageEditor,
    model_id: str | None,
    ledger: CostLedger | None,
) -> tuple[Image.Image, float]:
    """AI-extend the margins, then paste the original pixels back so the product stays exact.

    The canvas is padded to the nearest aspect ratio the editor supports and that ratio is
    requested, so the AI output maps back onto the canvas by a plain resize, without shifting.
    """
    canvas = rendered.image
    ratio = nearest_supported_aspect_ratio(profile.aspect_ratio or f"{canvas.width}:{canvas.height}")
    assert ratio is not None
    padded, window = _pad_to_aspect(canvas, ratio)
    result = await editor.edit(
        await asyncio.to_thread(_png_bytes, padded),
        f"{OUTPAINT_INSTRUCTION}{PRESERVE_PRODUCT_CLAUSE} {NO_INVENTED_BRANDING_CLAUSE}",
        model_id=model_id,
        media_type="image/png",
        aspect_ratio=ratio,
    )
    extended = await asyncio.to_thread(_merge_outpaint, result.data, rendered, padded.size, window)
    cost = result.cost_usd
    if cost is None:  # unknown provider cost: charge the price-table estimate, like EditFromPhoto
        estimate = getattr(editor, "estimate_cost", None)
        cost = estimate(model_id or getattr(editor, "default_model", "") or "", 1) if estimate else None
    if ledger is not None and cost is not None:
        ledger.record(provider=result.provider, model_id=result.model_id, cost_usd=cost)
    return extended, cost or 0.0


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _merge_outpaint(
    data: bytes, rendered: RenderedFormat, padded_size: tuple[int, int], window: tuple[int, int, int, int]
) -> Image.Image:
    """Map the AI output back onto the canvas and paste the original pixels over the product."""
    extended = Image.open(io.BytesIO(data)).convert("RGB").resize(padded_size, Image.LANCZOS).crop(window)
    left, top, right, bottom = rendered.placed
    extended.paste(rendered.image.crop((left, top, right, bottom)), (left, top))
    return extended


def _pad_to_aspect(canvas: Image.Image, ratio: str) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """`canvas` centered on a flat margin of its own corner color, at `ratio` ("w:h").

    Returns the padded image and the canvas window inside it.
    """
    rw, rh = (int(part) for part in ratio.split(":"))
    width, height = canvas.size
    taller = width * rh < height * rw  # the canvas is narrower than the ratio: pad the sides
    size = (round(height * rw / rh), height) if taller else (width, round(width * rh / rw))
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    padded = Image.new("RGB", size, canvas.getpixel((0, 0)))
    padded.paste(canvas, (left, top))
    return padded, (left, top, left + width, top + height)


def _cover_window(
    size: tuple[int, int], aspect: float, subject: Box | None
) -> tuple[int, int, int, int] | None:
    """Largest `aspect` window inside `size`, centered (on the subject when given).

    None when it would drop more than `MAX_COVER_CROP` of a side or would cut the subject.
    """
    width, height = size
    w, h = (width, width / aspect) if width / height <= aspect else (height * aspect, height)
    if min(w / width, h / height) < 1 - MAX_COVER_CROP:
        return None
    cx, cy = width / 2, height / 2
    if subject is not None:
        sl, st, sr, sb = subject.to_pixels(width, height)
        if sr - sl > w or sb - st > h:
            return None
        cx, cy = (sl + sr) / 2, (st + sb) / 2
    left = min(max(0.0, cx - w / 2), width - w)
    top = min(max(0.0, cy - h / 2), height - h)
    return round(left), round(top), round(left + w), round(top + h)


def _is_cutout(image: Image.Image) -> bool:
    if "A" not in image.getbands():
        return False
    return bool(np.any(np.asarray(image.getchannel("A")) < 255))


def _has_overlay_zone(profile: OutputProfile) -> bool:
    return profile.layout is not None and profile.layout.overlay_box() is not None


def _placed(
    size: tuple[int, int], box: tuple[int, int, int, int], vertical_bias: float
) -> tuple[int, int, int, int]:
    """Horizontally centered in `box`, vertically at `vertical_bias` of the free space."""
    left, top, right, bottom = box
    x = left + (right - left - size[0]) // 2
    y = top + round((bottom - top - size[1]) * vertical_bias)
    return x, y, x + size[0], y + size[1]


def _blurred_fill(photo: Image.Image, size: tuple[int, int], tint: tuple[int, int, int]) -> Image.Image:
    small = (max(1, size[0] // BLUR_DOWNSCALE), max(1, size[1] // BLUR_DOWNSCALE))
    blurred = resize_cover(photo, *small).filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    blurred = blurred.resize(size, Image.BILINEAR)
    return Image.blend(blurred, Image.new("RGB", size, tint), BLUR_TINT)
