"""Text and logo overlays composed locally with Pillow, using the Brand Kit's colors and fonts.

The models never render the marketing copy: text is drawn here so it is always spelled right and
can be edited. Everything is drawn inside the profile's overlay zone (`WebLayout.overlay_box`),
which never overlaps the product zone, and every text is auto-fitted (shrunk and wrapped) to its
slot. Rendering is deterministic: same inputs, same pixels.

Stack, top to bottom: logo, promo pill, headline, then a row with price and CTA pill.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

from lookpress.core.domain import BrandKit, OutputProfile
from lookpress.core.domain.layout import Box
from lookpress.web_media.product_shot import fit_inside

DEFAULT_FONTS_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
DEFAULT_DISPLAY_FONT = "LilitaOne-Regular.ttf"
DEFAULT_BODY_FONT = "Poppins-SemiBold.ttf"
FALLBACK_BAND = 0.24  # share of the safe area used at the bottom when a profile has no overlay zone
ELLIPSIS = "…"

# Relative heights of the stacked blocks inside the overlay zone.
_WEIGHTS = {"logo": 0.2, "promo": 0.17, "headline": 0.5, "row": 0.28}
_PADDING = 0.08  # of the zone's short side
_GAP = 0.05  # of the inner height, between blocks
_PILL_HEIGHT = 1.8  # pill height / text height
_PILL_SIDE = 0.6  # horizontal pill padding / text height
_CORNER = 0.05  # panel corner radius / short side


@dataclass(frozen=True)
class OverlayContent:
    headline: str = ""
    price: str = ""
    cta: str = ""
    promo: str = ""
    show_logo: bool = False

    @property
    def has_text(self) -> bool:
        return any(t.strip() for t in (self.headline, self.price, self.cta, self.promo))


@dataclass(frozen=True)
class FittedText:
    lines: list[str]
    size: int
    width: int
    height: int
    line_height: int
    font_path: Path

    @property
    def font(self) -> ImageFont.FreeTypeFont:
        return _font(str(self.font_path), self.size)


def fit_text(
    text: str,
    font_path: Path,
    max_width: int,
    max_height: int,
    *,
    max_lines: int = 1,
    min_size: int = 10,
    max_size: int | None = None,
) -> FittedText:
    """Largest font size at which `text`, word-wrapped to at most `max_lines`, fits the box.

    If nothing fits even at `min_size`, the text is laid out at `min_size` and truncated with
    an ellipsis so it still stays inside the box horizontally.
    """
    words = text.split()
    low, high = min_size, max(min_size, max_size or max_height)
    best: FittedText | None = None
    while low <= high:
        size = (low + high) // 2
        layout = _layout(words, font_path, size, max_width, max_lines)
        if layout is not None and layout.height <= max_height:
            best, low = layout, size + 1
        else:
            high = size - 1
    return best or _truncated(words, font_path, min_size, max_width, max_lines)


def compose_overlay(
    image: Image.Image,
    content: OverlayContent,
    profile: OutputProfile,
    brand_kit: BrandKit,
    *,
    fonts_dir: Path = DEFAULT_FONTS_DIR,
) -> Image.Image:
    """Return a copy of `image` with the brand panel, texts and logo drawn in the overlay zone."""
    out = image.convert("RGB")
    logo = brand_kit.logo_path if content.show_logo else None
    if not content.has_text and logo is None:
        return out.copy() if out is image else out

    display = _font_path(brand_kit.fonts[0] if brand_kit.fonts else DEFAULT_DISPLAY_FONT, fonts_dir)
    body = _font_path(brand_kit.fonts[1] if len(brand_kit.fonts) > 1 else DEFAULT_BODY_FONT, fonts_dir)
    roles = brand_kit.roles()
    primary, accent, light = (ImageColor.getrgb(c)[:3] for c in (roles.primary, roles.accent, roles.light))

    left, top, right, bottom = _overlay_zone(profile).to_pixels(*out.size)
    short = min(right - left, bottom - top)
    draw = ImageDraw.Draw(out)
    draw.rounded_rectangle((left, top, right - 1, bottom - 1), radius=round(short * _CORNER), fill=light)

    pad = round(short * _PADDING)
    inner = (left + pad, top + pad, right - pad, bottom - pad)
    centered = profile.layout is None or profile.layout.overlay_side in (None, "top", "bottom")
    blocks = _blocks(content, logo)
    inner_w, inner_h = inner[2] - inner[0], inner[3] - inner[1]
    gap = round(inner_h * _GAP)
    usable = inner_h - gap * (len(blocks) - 1)
    total_weight = sum(_WEIGHTS[b] for b in blocks)
    slots = {b: max(1, int(usable * _WEIGHTS[b] / total_weight)) for b in blocks}

    rendered = [_measure(b, content, logo, inner_w, slots[b], display, body) for b in blocks]
    y = inner[1] + (inner_h - sum(r[1] for r in rendered) - gap * (len(rendered) - 1)) // 2
    for width, height, paint in rendered:
        x = inner[0] + (inner_w - width) // 2 if centered else inner[0]
        paint(out, draw, x, y, primary=primary, accent=accent, light=light)
        y += height + gap
    return out


# --- blocks ----------------------------------------------------------------------------


def _blocks(content: OverlayContent, logo: Path | None) -> list[str]:
    blocks = []
    if logo is not None:
        blocks.append("logo")
    if content.promo.strip():
        blocks.append("promo")
    if content.headline.strip():
        blocks.append("headline")
    if content.price.strip() or content.cta.strip():
        blocks.append("row")
    return blocks


def _measure(block, content, logo, max_w, max_h, display, body):
    """(width, height, painter) for one block fitted into `max_w x max_h`."""
    if block == "logo":
        mark = fit_inside(_load_logo(logo), max_w, max_h)

        def paint_logo(out, draw, x, y, **_):
            out.paste(mark, (x, y), mark)

        return mark.width, mark.height, paint_logo
    if block == "promo":
        return _pill(content.promo, body, max_w, max_h, fill="primary", ink="light")
    if block == "headline":
        fit = fit_text(content.headline, display, max_w, max_h, max_lines=3)

        def paint_headline(out, draw, x, y, *, primary, **_):
            _draw_lines(draw, fit, x, y, primary, center=True)

        return fit.width, fit.height, paint_headline
    return _row(content, display, body, max_w, max_h)


def _row(content, display, body, max_w, max_h):
    gap = round(max_h * 0.3)
    parts = []
    if content.price.strip():
        share = 0.42 if content.cta.strip() else 1.0
        price = fit_text(content.price, display, int((max_w - gap) * share), max_h)

        def paint_price(out, draw, x, y, *, primary, **_):
            _draw_lines(draw, price, x, y, primary)

        parts.append((price.width, price.height, paint_price))
    if content.cta.strip():
        used = parts[0][0] + gap if parts else 0
        parts.append(_pill(content.cta, body, max_w - used, max_h, fill="accent", ink="primary"))

    width = sum(p[0] for p in parts) + gap * (len(parts) - 1)
    height = max(p[1] for p in parts)

    def paint_row(out, draw, x, y, **colors):
        for part_w, part_h, paint in parts:
            paint(out, draw, x, y + (height - part_h) // 2, **colors)
            x += part_w + gap

    return width, height, paint_row


def _pill(text, font_path, max_w, max_h, *, fill, ink):
    text_h = max_h / _PILL_HEIGHT
    fit = fit_text(text, font_path, max(1, int(max_w - 2 * _PILL_SIDE * text_h)), int(text_h))
    pad_x = round(_PILL_SIDE * fit.height)
    pad_y = round((_PILL_HEIGHT - 1) * fit.height / 2)
    width, height = fit.width + 2 * pad_x, fit.height + 2 * pad_y

    def paint_pill(out, draw, x, y, **colors):
        draw.rounded_rectangle((x, y, x + width - 1, y + height - 1), radius=height // 2, fill=colors[fill])
        _draw_lines(draw, fit, x + pad_x, y + pad_y, colors[ink])

    return width, height, paint_pill


def _draw_lines(draw, fit: FittedText, x: int, y: int, color, *, center: bool = False) -> None:
    font = fit.font
    for i, line in enumerate(fit.lines):
        x0, _, x1, _ = font.getbbox(line, anchor="la")
        offset = (fit.width - (x1 - x0)) // 2 if center else 0
        draw.text((x + offset - x0, y + i * fit.line_height), line, font=font, fill=color, anchor="la")


# --- text layout -----------------------------------------------------------------------


@cache
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _text_width(font: ImageFont.FreeTypeFont, text: str) -> int:
    x0, _, x1, _ = font.getbbox(text, anchor="la")
    return x1 - x0


def _line_height(font: ImageFont.FreeTypeFont) -> int:
    ascent, descent = font.getmetrics()
    return ascent + descent


def _layout(
    words: list[str], font_path: Path, size: int, max_width: int, max_lines: int
) -> FittedText | None:
    font = _font(str(font_path), size)
    lines: list[str] = []
    for word in words:
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and _text_width(font, candidate) <= max_width:
            lines[-1] = candidate
        elif _text_width(font, word) <= max_width:
            lines.append(word)
        else:
            return None
        if len(lines) > max_lines:
            return None
    return _fitted(lines, font_path, size)


def _truncated(words: list[str], font_path: Path, size: int, max_width: int, max_lines: int) -> FittedText:
    font = _font(str(font_path), size)
    lines: list[str] = []
    for word in words:
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and _text_width(font, candidate) <= max_width:
            lines[-1] = candidate
        elif len(lines) < max_lines:
            lines.append(word)
        else:
            lines[-1] += f" {word}"  # overflow: trimmed with an ellipsis below
            break
    lines = [_ellipsize(font, line, max_width) for line in lines[:max_lines]]
    return _fitted(lines, font_path, size)


def _ellipsize(font: ImageFont.FreeTypeFont, line: str, max_width: int) -> str:
    if _text_width(font, line) <= max_width:
        return line
    while line and _text_width(font, line + ELLIPSIS) > max_width:
        line = line[:-1]
    return (line.rstrip() + ELLIPSIS) if line else ""


def _fitted(lines: list[str], font_path: Path, size: int) -> FittedText:
    font = _font(str(font_path), size)
    line_height = _line_height(font)
    width = max((_text_width(font, line) for line in lines), default=0)
    return FittedText(lines, size, width, line_height * len(lines), line_height, font_path)


# --- resources -------------------------------------------------------------------------


def _overlay_zone(profile: OutputProfile) -> Box:
    layout = profile.layout
    if layout is not None and (zone := layout.overlay_box()) is not None:
        return zone
    safe = layout.safe_box() if layout is not None else Box(0.0, 0.0, 1.0, 1.0)
    return Box(safe.left, safe.bottom - safe.height * FALLBACK_BAND, safe.right, safe.bottom)


def _font_path(name: str, fonts_dir: Path) -> Path:
    path = Path(name) if Path(name).is_absolute() else fonts_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"font not found: {name} (looked in {fonts_dir})")
    return path


def _load_logo(path: Path | None) -> Image.Image:
    if path is None or not path.is_file():
        raise FileNotFoundError(f"brand logo not found: {path}")
    with Image.open(path) as logo:
        return logo.convert("RGBA")
