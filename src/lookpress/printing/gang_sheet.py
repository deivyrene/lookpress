"""DTF gang sheet (roll) packer: shelf packing with optional 90-degree rotation and 300 DPI PNG export."""

import io
from collections.abc import Sequence
from dataclasses import dataclass, field

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt

from lookpress.printing.placement import DEFAULT_DPI, cm_to_px


class RollProfile(BaseModel):
    """Physical constraints of a print shop's DTF roll or desktop transfer sheet."""

    id: str
    name: str
    roll_width_cm: PositiveFloat
    usable_width_cm: PositiveFloat
    max_length_cm: PositiveFloat
    margin_cm: float = Field(default=0.5, ge=0.0)
    gap_cm: float = Field(default=0.6, ge=0.0)
    dpi: PositiveInt = DEFAULT_DPI


ROLL_PROFILES: tuple[RollProfile, ...] = (
    RollProfile(
        id="dtf_58cm",
        name="58 cm DTF Roll (56 cm usable x 100 cm)",
        roll_width_cm=58.0,
        usable_width_cm=56.0,
        max_length_cm=100.0,
        margin_cm=1.0,
        gap_cm=0.6,
    ),
    RollProfile(
        id="dtf_60cm",
        name="60 cm DTF Roll (58 cm usable x 100 cm)",
        roll_width_cm=60.0,
        usable_width_cm=58.0,
        max_length_cm=100.0,
        margin_cm=1.0,
        gap_cm=0.6,
    ),
    RollProfile(
        id="home_a3",
        name="A3 Sheet (29.7 x 42 cm)",
        roll_width_cm=29.7,
        usable_width_cm=28.7,
        max_length_cm=42.0,
        margin_cm=0.5,
        gap_cm=0.5,
    ),
    RollProfile(
        id="home_a4",
        name="A4 Sheet (21 x 29.7 cm)",
        roll_width_cm=21.0,
        usable_width_cm=20.0,
        max_length_cm=29.7,
        margin_cm=0.5,
        gap_cm=0.5,
    ),
)

ROLL_PROFILES_BY_ID: dict[str, RollProfile] = {p.id: p for p in ROLL_PROFILES}


@dataclass(frozen=True)
class SheetItem:
    name: str
    image_bytes: bytes = field(repr=False)
    width_cm: float
    quantity: int = 1
    allow_rotate: bool = True


@dataclass(frozen=True)
class PlacedItem:
    name: str
    sheet_index: int
    x_cm: float
    y_cm: float
    width_cm: float
    height_cm: float
    rotated: bool


@dataclass(frozen=True)
class GangSheetResult:
    sheets: list[bytes] = field(repr=False)
    previews: list[Image.Image] = field(repr=False)
    placements: list[PlacedItem]
    utilization_pct: float
    total_prints: int
    cost_per_print: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class _PreparedPiece:
    name: str
    image: Image.Image
    width_cm: float
    height_cm: float
    allow_rotate: bool


@dataclass
class _Shelf:
    y_cm: float
    height_cm: float
    used_width_cm: float = 0.0


@dataclass
class _SheetState:
    shelves: list[_Shelf] = field(default_factory=list)
    used_height_cm: float = 0.0


def _load_piece(item: SheetItem) -> _PreparedPiece:
    if item.width_cm <= 0:
        raise ValueError(f"width for '{item.name}' must be positive")
    if item.quantity <= 0:
        raise ValueError(f"quantity for '{item.name}' must be at least 1")
    with Image.open(io.BytesIO(item.image_bytes)) as img:
        img.load()
        rgba = img.convert("RGBA")
    aspect = rgba.height / rgba.width
    return _PreparedPiece(
        name=item.name,
        image=rgba,
        width_cm=item.width_cm,
        height_cm=round(item.width_cm * aspect, 3),
        allow_rotate=item.allow_rotate,
    )


def _best_orientation(
    piece: _PreparedPiece,
    usable_width_cm: float,
    usable_height_cm: float,
) -> tuple[float, float, bool]:
    """Pick the orientation that fits the sheet with minimum shelf height."""
    w, h = piece.width_cm, piece.height_cm
    normal_fits = w <= usable_width_cm and h <= usable_height_cm
    rotated_fits = piece.allow_rotate and h <= usable_width_cm and w <= usable_height_cm

    if not normal_fits and not rotated_fits:
        raise ValueError(
            f"'{piece.name}' ({w:.1f} x {h:.1f} cm) does not fit inside the usable sheet area "
            f"({usable_width_cm:.1f} x {usable_height_cm:.1f} cm)."
        )
    if normal_fits and not rotated_fits:
        return w, h, False
    if rotated_fits and not normal_fits:
        return h, w, True
    # Both fit: prefer the orientation with smaller height to pack tighter shelves.
    if w < h:
        return h, w, True
    return w, h, False


def _render_preview(sheet: Image.Image, max_height: int = 1200) -> Image.Image:
    """Create a lightweight checkerboard RGB preview of a transparent gang sheet."""
    scale = min(1.0, max_height / max(sheet.height, 1))
    pw = max(1, round(sheet.width * scale))
    ph = max(1, round(sheet.height * scale))
    thumb = sheet.resize((pw, ph), Image.Resampling.LANCZOS)

    tile = 16
    bg = Image.new("RGB", (pw, ph), (240, 240, 243))
    draw = ImageDraw.Draw(bg)
    for y in range(0, ph, tile):
        for x in range(0, pw, tile):
            if ((x // tile) + (y // tile)) % 2 == 1:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill=(226, 226, 232))

    bg.paste(thumb, (0, 0), thumb)
    draw.rectangle((0, 0, pw - 1, ph - 1), outline=(217, 70, 143), width=2)
    return bg


def build_gang_sheet(
    items: Sequence[SheetItem],
    profile: RollProfile,
    *,
    price_per_sheet: float | None = None,
) -> GangSheetResult:
    """Pack `items` onto one or more sheets using shelf packing (FFDH) and render 300 DPI PNGs."""
    if not items:
        raise ValueError("add at least one artwork item to build a gang sheet")

    usable_w = profile.usable_width_cm
    usable_h = profile.max_length_cm - 2 * profile.margin_cm
    if usable_h <= 0:
        raise ValueError("sheet margins exceed max sheet length")

    # Expand quantities and sort largest height first (FFDH).
    expanded: list[tuple[_PreparedPiece, float, float, bool]] = []
    for item in items:
        piece = _load_piece(item)
        pw, ph, rotated = _best_orientation(piece, usable_w, usable_h)
        for _ in range(item.quantity):
            expanded.append((piece, pw, ph, rotated))

    expanded.sort(key=lambda entry: (-entry[2], -entry[1]))

    sheets_state: list[_SheetState] = [_SheetState()]
    placed_with_img: list[tuple[PlacedItem, Image.Image]] = []

    for piece, pw, ph, rotated in expanded:
        placed = False
        for sheet_idx, state in enumerate(sheets_state):
            # Try fitting on an existing shelf.
            for shelf in state.shelves:
                next_x = shelf.used_width_cm + (profile.gap_cm if shelf.used_width_cm > 0 else 0.0)
                if next_x + pw <= usable_w + 1e-6 and ph <= shelf.height_cm + 1e-6:
                    x_cm = profile.margin_cm + next_x
                    y_cm = profile.margin_cm + shelf.y_cm
                    shelf.used_width_cm = next_x + pw
                    placed_with_img.append(
                        (
                            PlacedItem(
                                name=piece.name,
                                sheet_index=sheet_idx,
                                x_cm=round(x_cm, 2),
                                y_cm=round(y_cm, 2),
                                width_cm=round(pw, 2),
                                height_cm=round(ph, 2),
                                rotated=rotated,
                            ),
                            piece.image,
                        )
                    )
                    placed = True
                    break
            if placed:
                break

            # Try opening a new shelf on this sheet.
            next_y = state.used_height_cm + (profile.gap_cm if state.shelves else 0.0)
            if next_y + ph <= usable_h + 1e-6:
                shelf = _Shelf(y_cm=next_y, height_cm=ph, used_width_cm=pw)
                state.shelves.append(shelf)
                state.used_height_cm = next_y + ph
                placed_with_img.append(
                    (
                        PlacedItem(
                            name=piece.name,
                            sheet_index=sheet_idx,
                            x_cm=round(profile.margin_cm, 2),
                            y_cm=round(profile.margin_cm + next_y, 2),
                            width_cm=round(pw, 2),
                            height_cm=round(ph, 2),
                            rotated=rotated,
                        ),
                        piece.image,
                    )
                )
                placed = True
                break

        if not placed:
            sheet_idx = len(sheets_state)
            new_state = _SheetState(
                shelves=[_Shelf(y_cm=0.0, height_cm=ph, used_width_cm=pw)],
                used_height_cm=ph,
            )
            sheets_state.append(new_state)
            placed_with_img.append(
                (
                    PlacedItem(
                        name=piece.name,
                        sheet_index=sheet_idx,
                        x_cm=round(profile.margin_cm, 2),
                        y_cm=round(profile.margin_cm, 2),
                        width_cm=round(pw, 2),
                        height_cm=round(ph, 2),
                        rotated=rotated,
                    ),
                    piece.image,
                )
            )

    # Render each sheet at 300 DPI.
    sheet_w_px = cm_to_px(profile.roll_width_cm, profile.dpi)
    sheet_h_px = cm_to_px(profile.max_length_cm, profile.dpi)
    canvases = [Image.new("RGBA", (sheet_w_px, sheet_h_px), (0, 0, 0, 0)) for _ in sheets_state]

    for placement, src_img in placed_with_img:
        art = src_img.rotate(90, expand=True) if placement.rotated else src_img
        target_w = cm_to_px(placement.width_cm, profile.dpi)
        target_h = cm_to_px(placement.height_cm, profile.dpi)
        resized = art.resize((target_w, target_h), Image.Resampling.LANCZOS)
        x_px = cm_to_px(placement.x_cm, profile.dpi)
        y_px = cm_to_px(placement.y_cm, profile.dpi)
        canvases[placement.sheet_index].paste(resized, (x_px, y_px), resized)

    sheet_bytes: list[bytes] = []
    previews: list[Image.Image] = []
    for canvas in canvases:
        buf = io.BytesIO()
        canvas.save(buf, format="PNG", dpi=(profile.dpi, profile.dpi))
        sheet_bytes.append(buf.getvalue())
        previews.append(_render_preview(canvas))

    placements = [p for p, _ in placed_with_img]
    used_area = sum(p.width_cm * p.height_cm for p in placements)
    total_area = len(canvases) * usable_w * usable_h
    utilization_pct = round(min(100.0, (used_area / total_area) * 100.0), 1) if total_area > 0 else 0.0

    total_prints = len(placements)
    cost_per_print = (
        round((price_per_sheet * len(canvases)) / total_prints, 2)
        if price_per_sheet is not None and price_per_sheet > 0 and total_prints > 0
        else None
    )

    warnings: list[str] = []
    if len(canvases) > 1:
        warnings.append(f"Items spanned {len(canvases)} sheets to fit within {profile.max_length_cm:.0f} cm.")

    return GangSheetResult(
        sheets=sheet_bytes,
        previews=previews,
        placements=placements,
        utilization_pct=utilization_pct,
        total_prints=total_prints,
        cost_per_print=cost_per_print,
        warnings=warnings,
    )
