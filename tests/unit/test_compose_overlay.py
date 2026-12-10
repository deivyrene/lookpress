from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

from lookpress.core.domain import BrandKit, OutputProfile
from lookpress.infrastructure.brand_kit_loader import DEFAULT_BRAND_KIT_PATH, load_brand_kit
from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.web_media.compose_overlay import (
    DEFAULT_FONTS_DIR,
    OverlayContent,
    compose_overlay,
    fit_text,
)

DISPLAY = DEFAULT_FONTS_DIR / "LilitaOne-Regular.ttf"


@pytest.fixture(scope="module")
def profiles() -> dict[str, OutputProfile]:
    return {p.id: p for p in load_profile_registry().by_module("web_media")}


@pytest.fixture(scope="module")
def default_kit() -> BrandKit:
    return load_brand_kit(DEFAULT_BRAND_KIT_PATH)


def _canvas(profile: OutputProfile, color=(120, 160, 200)) -> Image.Image:
    return Image.new("RGB", (profile.width_px, profile.height_px), color)


def _changed_bbox(before: Image.Image, after: Image.Image) -> tuple[int, int, int, int]:
    diff = np.any(np.asarray(before) != np.asarray(after), axis=-1)
    ys, xs = np.nonzero(diff)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


CONTENT = OverlayContent(
    headline="No drama, just coffee", price="$14.990", cta="Shop now", promo="-20% today"
)


def test_default_brand_kit_is_seeded(default_kit: BrandKit) -> None:
    assert default_kit.name == "Lookpress Studio"
    assert [c.upper() for c in default_kit.colors] == [
        "#1C1C1E",
        "#D9468F",
        "#F7F7F5",
        "#52525B",
        "#E4E4E7",
    ]
    assert default_kit.logo_path is None
    assert "apparel" in (default_kit.tone or "")
    for font in default_kit.fonts:
        assert (DEFAULT_FONTS_DIR / font).is_file()


def test_bundled_fonts_ship_with_their_ofl_license() -> None:
    licenses = sorted(p.name for p in DEFAULT_FONTS_DIR.glob("OFL*.txt"))

    assert licenses == ["OFL-LilitaOne.txt", "OFL-Poppins.txt"]


@pytest.mark.parametrize("profile_id", ["ig_post_4x5", "ig_post_1x1", "story", "banner_hero"])
def test_everything_is_drawn_inside_the_overlay_zone(profiles, default_kit, profile_id) -> None:
    profile = profiles[profile_id]
    base = _canvas(profile)

    out = compose_overlay(base, CONTENT, profile, default_kit)

    assert out.size == base.size and out.mode == "RGB"
    left, top, right, bottom = profile.layout.overlay_box().to_pixels(*base.size)
    x0, y0, x1, y1 = _changed_bbox(base, out)
    assert left <= x0 and top <= y0 and x1 <= right and y1 <= bottom


def test_uses_brand_colors(profiles, default_kit) -> None:
    profile = profiles["ig_post_1x1"]

    out = np.asarray(compose_overlay(_canvas(profile), CONTENT, profile, default_kit))

    for color in [(0x1C, 0x1C, 0x1E), (0xD9, 0x46, 0x8F), (0xF7, 0xF7, 0xF5)]:
        assert np.any(np.all(out == color, axis=-1)), color


def test_is_deterministic(profiles, default_kit) -> None:
    profile = profiles["story"]

    first = compose_overlay(_canvas(profile), CONTENT, profile, default_kit)
    second = compose_overlay(_canvas(profile), CONTENT, profile, default_kit)

    assert first.tobytes() == second.tobytes()


def test_long_headlines_shrink_and_wrap_to_fit(profiles, default_kit) -> None:
    profile = profiles["banner_hero"]
    long = OverlayContent(headline="Coffee latte americano cappuccino mocha " * 4, cta="Shop")
    base = _canvas(profile)

    out = compose_overlay(base, long, profile, default_kit)

    left, top, right, bottom = profile.layout.overlay_box().to_pixels(*base.size)
    x0, y0, x1, y1 = _changed_bbox(base, out)
    assert left <= x0 and top <= y0 and x1 <= right and y1 <= bottom


def test_fit_text_wraps_and_respects_the_box() -> None:
    fit = fit_text("NO DRAMA just COFFEE and more coffee please", DISPLAY, 300, 200, max_lines=3)

    assert 1 < len(fit.lines) <= 3
    assert fit.width <= 300 and fit.height <= 200
    bigger = fit_text("NO DRAMA", DISPLAY, 300, 200, max_lines=3)
    assert bigger.size > fit.size


def test_fit_text_never_goes_below_the_minimum_size() -> None:
    fit = fit_text("word " * 200, DISPLAY, 50, 20, max_lines=1, min_size=10)

    assert fit.size == 10


def test_empty_content_returns_an_unchanged_copy(profiles, default_kit) -> None:
    profile = profiles["ig_post_1x1"]
    base = _canvas(profile)

    out = compose_overlay(base, OverlayContent(), profile, default_kit)

    assert out is not base
    assert out.tobytes() == base.tobytes()


def test_profiles_without_overlay_zone_use_a_bottom_band(profiles, default_kit) -> None:
    profile = profiles["lifestyle"]
    base = _canvas(profile)

    out = compose_overlay(base, OverlayContent(headline="Fresh roast"), profile, default_kit)

    _, y0, _, _ = _changed_bbox(base, out)
    assert y0 >= base.height * 0.6


def test_draws_the_logo_when_the_brand_kit_has_one(profiles, default_kit, tmp_path: Path) -> None:
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (40, 40), (1, 2, 3, 255)).save(logo)
    brand = default_kit.model_copy(update={"logo_path": logo})
    profile = profiles["ig_post_1x1"]

    out = np.asarray(compose_overlay(_canvas(profile), OverlayContent(show_logo=True), profile, brand))

    assert np.any(np.all(out == (1, 2, 3), axis=-1))


def test_missing_font_file_is_a_clear_error(profiles, default_kit) -> None:
    brand = default_kit.model_copy(update={"fonts": ["Nope.ttf"]})

    with pytest.raises(FileNotFoundError, match=r"Nope\.ttf"):
        compose_overlay(_canvas(profiles["story"]), CONTENT, profiles["story"], brand)


def test_brand_kit_without_fonts_falls_back_to_bundled_ones(profiles) -> None:
    profile = profiles["ig_post_1x1"]
    base = _canvas(profile)

    out = compose_overlay(base, CONTENT, profile, BrandKit(name="Plain"))

    assert out.tobytes() != base.tobytes()


def test_load_brand_kit_resolves_a_relative_logo(tmp_path: Path) -> None:
    (tmp_path / "logo.png").write_bytes(b"x")
    kit = tmp_path / "kit.yaml"
    kit.write_text("name: X\ncolors: ['#000000']\nlogo_path: logo.png\n", encoding="utf-8")

    assert load_brand_kit(kit).logo_path == tmp_path / "logo.png"


def test_load_brand_kit_reports_the_file_on_invalid_data(tmp_path: Path) -> None:
    kit = tmp_path / "bad.yaml"
    kit.write_text("name: X\ncolors: [red]\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"bad\.yaml"):
        load_brand_kit(kit)


def test_font_files_are_loadable() -> None:
    for path in DEFAULT_FONTS_DIR.glob("*.ttf"):
        assert ImageFont.truetype(str(path), 20).getbbox("Coffee")


def test_brand_roles_follow_the_color_order(default_kit: BrandKit) -> None:
    roles = default_kit.roles()

    assert (roles.primary, roles.accent, roles.light) == ("#1C1C1E", "#D9468F", "#F7F7F5")
    assert BrandKit(name="Mono", colors=["#111111"]).roles().accent == "#111111"
