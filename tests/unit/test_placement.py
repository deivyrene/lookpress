"""Unit tests for print placement presets and effective DPI resolution assessment."""

import pytest

from lookpress.printing.placement import (
    PLACEMENTS_BY_ID,
    assess_resolution,
    cm_to_px,
    px_to_cm,
)


def test_cm_and_px_roundtrip_at_300_dpi() -> None:
    px = cm_to_px(25.4, dpi=300)
    assert px == 3000
    assert px_to_cm(px, dpi=300) == pytest.approx(25.4, abs=0.01)


def test_assess_resolution_ready_at_300_dpi() -> None:
    # 28 cm at 300 DPI is ~3307 px
    assessment = assess_resolution(3400, 3400, 28.0)

    assert assessment.status == "ready"
    assert assessment.effective_dpi >= 300.0
    assert assessment.target_width_cm == 28.0
    assert assessment.target_height_cm == 28.0


def test_assess_resolution_recommends_upscale_for_moderate_dpi() -> None:
    # 2000 px across 28 cm ≈ 181 DPI
    assessment = assess_resolution(2000, 1500, 28.0)

    assert assessment.status == "upscale_recommended"
    assert 150.0 <= assessment.effective_dpi < 250.0
    assert assessment.target_height_cm == 21.0


def test_assess_resolution_flags_too_low_dpi() -> None:
    # 800 px across 28 cm ≈ 72 DPI
    assessment = assess_resolution(800, 800, 28.0)

    assert assessment.status == "too_low"
    assert assessment.effective_dpi < 150.0


def test_standard_placements_include_front_back_and_chest() -> None:
    assert {"full_front", "full_back", "left_chest", "sleeve"} <= set(PLACEMENTS_BY_ID)
