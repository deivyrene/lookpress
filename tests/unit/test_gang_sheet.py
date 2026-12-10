"""Unit tests for the DTF gang sheet packer."""

import io

import pytest
from PIL import Image

from lookpress.printing.gang_sheet import (
    ROLL_PROFILES_BY_ID,
    SheetItem,
    build_gang_sheet,
)
from lookpress.printing.placement import cm_to_px


def _png_bytes(width: int, height: int, color: tuple[int, int, int, int] = (200, 30, 80, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_packs_multiple_items_into_one_58cm_sheet_at_300_dpi() -> None:
    profile = ROLL_PROFILES_BY_ID["dtf_58cm"]
    items = [
        SheetItem(name="front-cat", image_bytes=_png_bytes(600, 600), width_cm=26.0, quantity=2),
        SheetItem(name="pocket-logo", image_bytes=_png_bytes(300, 300), width_cm=8.0, quantity=4),
    ]

    result = build_gang_sheet(items, profile, price_per_sheet=18.0)

    assert len(result.sheets) == 1
    assert len(result.previews) == 1
    assert result.total_prints == 6
    assert 0.0 < result.utilization_pct <= 100.0
    assert result.cost_per_print == 3.0

    with Image.open(io.BytesIO(result.sheets[0])) as sheet:
        assert sheet.mode == "RGBA"
        assert sheet.size == (cm_to_px(58.0, 300), cm_to_px(100.0, 300))
        assert round(sheet.info["dpi"][0]) == 300


def test_spills_onto_multiple_sheets_when_exceeding_one_meter() -> None:
    profile = ROLL_PROFILES_BY_ID["home_a4"]
    items = [SheetItem(name="chest", image_bytes=_png_bytes(400, 400), width_cm=18.0, quantity=3)]

    result = build_gang_sheet(items, profile)

    assert len(result.sheets) == 3
    assert result.total_prints == 3
    assert any("3 sheets" in w for w in result.warnings)


def test_rejects_item_wider_than_usable_roll() -> None:
    profile = ROLL_PROFILES_BY_ID["home_a4"]
    items = [SheetItem(name="huge", image_bytes=_png_bytes(500, 500), width_cm=35.0, quantity=1)]

    with pytest.raises(ValueError, match="does not fit"):
        build_gang_sheet(items, profile)


def test_rejects_empty_item_list() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_gang_sheet([], ROLL_PROFILES_BY_ID["dtf_58cm"])
