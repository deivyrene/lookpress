import io

import pytest
from PIL import Image, ImageCms
from pydantic import ValidationError

from lookpress.core.domain import OutputProfile, Transparency
from lookpress.core.domain.layout import Box
from lookpress.core.domain.output_profile import SafeArea, WebLayout
from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.printing.prepare_for_print import validate_against_profile
from lookpress.web_media.export import export_web

WEB_SIZES = {
    "ecommerce": (2000, 2000),
    "lifestyle": (1600, 1200),
    "on_model": (1080, 1350),
    "ig_post_4x5": (1080, 1350),
    "ig_post_1x1": (1080, 1080),
    "story": (1080, 1920),
    "banner_hero": (1920, 600),
}


@pytest.fixture(scope="module")
def web_profiles() -> dict[str, OutputProfile]:
    return {p.id: p for p in load_profile_registry().by_module("web_media")}


def _overlaps(a: Box, b: Box) -> bool:
    return a.left < b.right and b.left < a.right and a.top < b.bottom and b.top < a.bottom


def test_registry_loads_every_web_profile_with_its_size(web_profiles) -> None:
    assert {pid: (p.width_px, p.height_px) for pid, p in web_profiles.items()} == WEB_SIZES


def test_web_profiles_are_opaque_srgb_jpeg_or_webp(web_profiles) -> None:
    for profile in web_profiles.values():
        assert profile.format.value in {"jpeg", "webp"}
        assert profile.color_mode == "RGB"
        assert profile.transparency is Transparency.FORBIDDEN
        assert profile.layout is not None


def test_on_model_is_a_white_4x5_photo(web_profiles) -> None:
    profile = web_profiles["on_model"]

    assert profile.aspect_ratio == "4:5"
    assert profile.format.value == "jpeg"
    assert profile.layout.background == "#FFFFFF"
    assert profile.layout.overlay_box() is None


def test_ecommerce_is_centered_on_white_without_overlay(web_profiles) -> None:
    layout = web_profiles["ecommerce"].layout

    assert layout.background == "#FFFFFF"
    assert layout.overlay_box() is None
    product = layout.product_box()
    assert product.left == pytest.approx(1 - product.right)
    assert product.top == pytest.approx(1 - product.bottom)


@pytest.mark.parametrize("profile_id", ["ig_post_4x5", "ig_post_1x1", "story", "banner_hero"])
def test_social_formats_reserve_an_overlay_zone_away_from_the_product(web_profiles, profile_id) -> None:
    layout = web_profiles[profile_id].layout
    overlay, product, safe = layout.overlay_box(), layout.product_box(), layout.safe_box()

    assert overlay is not None
    assert not _overlaps(overlay, product)
    for box in (overlay, product):
        assert safe.left <= box.left and box.right <= safe.right
        assert safe.top <= box.top and box.bottom <= safe.bottom


def test_story_keeps_clear_of_the_instagram_ui(web_profiles) -> None:
    safe = web_profiles["story"].layout.safe_box()

    assert safe.top >= 0.12
    assert 1 - safe.bottom >= 0.15


def test_layout_rejects_an_overlay_that_leaves_no_room_for_the_product() -> None:
    with pytest.raises(ValidationError):
        WebLayout(overlay_side="bottom", overlay_fraction=0.95)
    with pytest.raises(ValidationError):
        WebLayout(safe_area=SafeArea(left=0.6, right=0.5))


def test_layout_rejects_a_bad_background_color() -> None:
    with pytest.raises(ValidationError):
        WebLayout(background="white")


@pytest.mark.parametrize("profile_id", sorted(WEB_SIZES))
def test_export_produces_a_file_that_passes_validation(web_profiles, profile_id) -> None:
    profile = web_profiles[profile_id]
    canvas = Image.new("RGBA", (profile.width_px, profile.height_px), (200, 120, 90, 128))

    data = export_web(canvas, profile)

    report = validate_against_profile(data, profile)
    assert report.ok, report.issues
    assert Image.open(io.BytesIO(data)).format == {"jpeg": "JPEG", "webp": "WEBP"}[profile.format.value]


def test_export_converts_embedded_color_profiles_to_srgb(web_profiles) -> None:
    profile = web_profiles["ig_post_1x1"]
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tagged = Image.new("RGB", (1080, 1080), (10, 200, 30))
    tagged.info["icc_profile"] = icc

    data = export_web(tagged, profile)

    out = Image.open(io.BytesIO(data))
    assert out.info.get("icc_profile") in (None, b"")
    assert out.mode == "RGB"


def test_export_refuses_the_wrong_size(web_profiles) -> None:
    with pytest.raises(ValueError, match="1080x1080"):
        export_web(Image.new("RGB", (10, 10)), web_profiles["ig_post_1x1"])


def test_product_box_can_ignore_the_overlay_band_when_there_is_no_text() -> None:
    layout = load_profile_registry().get("story").layout

    free = layout.product_box(reserve_overlay=False)

    safe = layout.safe_box()
    assert free.top > safe.top and free.bottom < safe.bottom  # padded safe area
    assert free.height > layout.product_box().height  # the empty text band is reclaimed
