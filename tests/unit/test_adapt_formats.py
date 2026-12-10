import io

import numpy as np
import pytest
from PIL import Image

from lookpress.core.domain import Box, OutputProfile
from lookpress.core.domain.generation import GeneratedImage
from lookpress.infrastructure.brand_kit_loader import load_brand_kit
from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.printing.prepare_for_print import validate_against_profile
from lookpress.web_media.adapt_formats import (
    FillStrategy,
    adapt_formats,
    render_format,
    smart_crop_window,
)
from lookpress.web_media.compose_overlay import OverlayContent

SOCIAL = ["ig_post_4x5", "ig_post_1x1", "story", "banner_hero"]
RED = (200, 30, 30)
MARKERS = [(10, 200, 10), (10, 10, 200), (200, 200, 10), (200, 10, 200)]


@pytest.fixture(scope="module")
def profiles() -> dict[str, OutputProfile]:
    return {p.id: p for p in load_profile_registry().by_module("web_media")}


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _cutout() -> Image.Image:
    image = Image.new("RGBA", (300, 400), (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (200, 300), (*RED, 255)), (50, 50))
    return image


def _photo_with_corner_markers(width: int = 600, height: int = 400) -> Image.Image:
    """Opaque photo whose four corners carry distinct solid markers (to detect any crop)."""
    photo = Image.new("RGB", (width, height), (230, 230, 230))
    s = 40
    for (x, y), color in zip(
        [(0, 0), (width - s, 0), (0, height - s), (width - s, height - s)], MARKERS, strict=True
    ):
        photo.paste(Image.new("RGB", (s, s), color), (x, y))
    return photo


def _has_color(image: Image.Image, color, tol: int = 12) -> bool:
    pixels = np.asarray(image.convert("RGB")).astype(int)
    return bool(np.any(np.all(np.abs(pixels - color) <= tol, axis=-1)))


def _bbox_of(image: Image.Image, color) -> tuple[int, int, int, int]:
    mask = np.all(np.abs(np.asarray(image).astype(int) - color) <= 6, axis=-1)
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


@pytest.mark.parametrize("profile_id", ["ecommerce", *SOCIAL])
def test_cutout_lands_whole_inside_the_product_zone(profiles, profile_id) -> None:
    profile = profiles[profile_id]

    canvas = render_format(_cutout(), profile).image

    assert canvas.size == (profile.width_px, profile.height_px)
    left, top, right, bottom = profile.layout.product_box().to_pixels(*canvas.size)
    x0, y0, x1, y1 = _bbox_of(canvas, RED)
    assert left <= x0 and top <= y0 and x1 <= right and y1 <= bottom


@pytest.mark.parametrize("fill", [FillStrategy.SOLID, FillStrategy.BLUR])
@pytest.mark.parametrize("profile_id", ["lifestyle", *SOCIAL])
def test_opaque_photos_are_never_cropped(profiles, profile_id, fill) -> None:
    canvas = render_format(_photo_with_corner_markers(), profiles[profile_id], fill=fill).image

    for marker in MARKERS:
        assert _has_color(canvas, marker), marker


def test_solid_fill_uses_the_profile_background_or_an_override(profiles) -> None:
    profile = profiles["story"]

    default = render_format(_photo_with_corner_markers(), profile).image
    override = render_format(_photo_with_corner_markers(), profile, background="#8C694D").image

    assert default.getpixel((2, 2)) == (0xFB, 0xFB, 0xFB)
    assert override.getpixel((2, 2)) == (0x8C, 0x69, 0x4D)


def test_blur_fill_is_derived_from_the_photo(profiles) -> None:
    photo = Image.new("RGB", (600, 400), (20, 90, 160))

    canvas = render_format(photo, profiles["story"], fill=FillStrategy.BLUR).image

    assert _has_color(Image.new("RGB", (1, 1), canvas.getpixel((2, 2))), (20, 90, 160), tol=60)


def test_smart_crop_window_keeps_the_subject_and_approaches_the_target_aspect() -> None:
    subject = Box(0.4, 0.3, 0.6, 0.7)  # in a 1000x500 image: 200x200 px subject

    window = smart_crop_window((1000, 500), subject, target_aspect=0.8)

    left, top, right, bottom = window
    assert left <= 400 and top <= 150 and right >= 600 and bottom >= 350
    assert (right - left) / (bottom - top) == pytest.approx(0.8, abs=0.01)


def test_smart_crop_window_never_cuts_a_subject_wider_than_the_target() -> None:
    subject = Box(0.05, 0.4, 0.95, 0.6)

    left, _, right, _ = smart_crop_window((1000, 500), subject, target_aspect=0.5)

    assert left <= 50 and right >= 950


def test_smart_crop_trims_empty_borders_around_the_subject(profiles) -> None:
    photo = Image.new("RGB", (1600, 800), (230, 230, 230))
    photo.paste(Image.new("RGB", (200, 300), RED), (700, 250))
    profile = profiles["ig_post_1x1"]
    subject = Box(700 / 1600, 250 / 800, 900 / 1600, 550 / 800)

    plain = render_format(photo, profile).image
    cropped = render_format(photo, profile, subject=subject).image

    plain_h = _bbox_of(plain, RED)[3] - _bbox_of(plain, RED)[1]
    cropped_h = _bbox_of(cropped, RED)[3] - _bbox_of(cropped, RED)[1]
    assert cropped_h > plain_h * 1.5


async def test_adapt_formats_exports_validated_files_for_every_profile(profiles) -> None:
    selected = [profiles[p] for p in ["ecommerce", *SOCIAL]]

    assets = await adapt_formats(_png(_cutout()), selected)

    assert [a.profile_id for a in assets] == ["ecommerce", *SOCIAL]
    for asset, profile in zip(assets, selected, strict=True):
        assert asset.report.ok, asset.report.issues
        assert validate_against_profile(asset.data, profile).ok
        assert asset.media_type in {"image/jpeg", "image/webp"}
        assert asset.cost_usd == 0


async def test_overlay_is_applied_only_where_the_profile_has_an_overlay_zone(profiles) -> None:
    brand = load_brand_kit()
    content = OverlayContent(headline="Just coffee", cta="Shop")
    selected = [profiles["ecommerce"], profiles["ig_post_1x1"]]

    plain = await adapt_formats(_png(_cutout()), selected)
    with_text = await adapt_formats(_png(_cutout()), selected, overlay=content, brand_kit=brand)

    assert with_text[0].data == plain[0].data
    assert with_text[1].data != plain[1].data
    assert with_text[1].overlay_applied and not with_text[0].overlay_applied


class FakeEditor:
    provider = "openrouter"

    def __init__(self) -> None:
        self.instructions: list[str] = []

    async def edit(
        self, image, instruction, *, model_id=None, media_type="image/png", aspect_ratio=None
    ) -> GeneratedImage:
        self.instructions.append(instruction)
        source = Image.open(io.BytesIO(image))
        # The "AI" repaints everything, including the product, at another resolution.
        noisy = Image.new("RGB", (source.width // 2, source.height // 2), (90, 60, 40))
        return GeneratedImage(_png(noisy), "image/png", "openrouter", "nano", 0.04, 12.0)


async def test_outpaint_fills_margins_with_ai_but_keeps_the_original_pixels(profiles) -> None:
    editor = FakeEditor()
    photo = _photo_with_corner_markers()

    [asset] = await adapt_formats(_png(photo), [profiles["story"]], fill=FillStrategy.OUTPAINT, editor=editor)

    assert len(editor.instructions) == 1
    assert "unchanged" in editor.instructions[0]
    assert "unbranded" in editor.instructions[0]  # no invented labels/logos in the margins
    canvas = Image.open(io.BytesIO(asset.data))
    assert _has_color(canvas, (90, 60, 40))  # AI margin
    for marker in MARKERS:  # original pixels re-pasted over the AI output
        assert _has_color(canvas, marker), marker
    assert asset.cost_usd == pytest.approx(0.04)
    assert asset.strategy == "outpaint"
    assert asset.report.ok


async def test_outpaint_records_its_cost_in_the_ledger(profiles) -> None:
    class Ledger:
        def __init__(self) -> None:
            self.entries: list = []

        def record(self, *, provider, model_id, cost_usd):
            self.entries.append((provider, model_id, cost_usd))

    ledger = Ledger()

    await adapt_formats(
        _png(_photo_with_corner_markers()),
        [profiles["story"]],
        fill=FillStrategy.OUTPAINT,
        editor=FakeEditor(),
        ledger=ledger,
    )

    assert ledger.entries == [("openrouter", "nano", 0.04)]


async def test_outpaint_without_editor_falls_back_to_blur_with_a_warning(profiles) -> None:
    [asset] = await adapt_formats(_png(_photo_with_corner_markers()), [profiles["story"]], fill="outpaint")

    assert asset.strategy == "blur"
    assert any("outpaint" in w for w in asset.warnings)


async def test_cutouts_use_a_solid_background_even_when_blur_is_asked(profiles) -> None:
    [asset] = await adapt_formats(_png(_cutout()), [profiles["ig_post_1x1"]], fill=FillStrategy.BLUR)

    assert asset.strategy == "solid"


def _wide_cutout() -> Image.Image:
    """A t-shirt-like cut-out: wider than tall."""
    image = Image.new("RGBA", (420, 360), (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (400, 340), (*RED, 255)), (10, 10))
    return image


@pytest.mark.parametrize("profile_id", ["story", "ig_post_4x5"])
async def test_without_overlay_text_the_product_sits_at_the_optical_center(profiles, profile_id) -> None:
    [asset] = await adapt_formats(_png(_wide_cutout()), [profiles[profile_id]])

    image = Image.open(io.BytesIO(asset.data)).convert("RGB")
    _, y0, _, y1 = _bbox_of(image, RED)
    center = (y0 + y1) / 2 / image.height
    assert 0.42 <= center <= 0.5  # slightly above the middle, no empty bottom half


async def test_with_overlay_text_the_product_leaves_the_text_band_free(profiles) -> None:
    story = profiles["story"]
    overlay = OverlayContent(headline="No drama, just coffee")

    [asset] = await adapt_formats(_png(_wide_cutout()), [story], overlay=overlay, brand_kit=load_brand_kit())

    image = Image.open(io.BytesIO(asset.data)).convert("RGB")
    _, _, _, y1 = _bbox_of(image, RED)
    band_top = story.layout.overlay_box().to_pixels(story.width_px, story.height_px)[1]
    assert y1 <= band_top


async def test_banner_centers_the_product_without_a_headline_and_right_aligns_it_with_one(
    profiles,
) -> None:
    banner = profiles["banner_hero"]

    [plain] = await adapt_formats(_png(_wide_cutout()), [banner])
    [titled] = await adapt_formats(
        _png(_wide_cutout()), [banner], overlay=OverlayContent(headline="Hola"), brand_kit=load_brand_kit()
    )

    def center_x(asset) -> float:
        x0, _, x1, _ = _bbox_of(Image.open(io.BytesIO(asset.data)).convert("RGB"), RED)
        return (x0 + x1) / 2 / banner.width_px

    assert abs(center_x(plain) - 0.5) <= 0.02
    assert center_x(titled) > 0.6


async def test_crop_fill_covers_the_frame_when_the_aspect_is_close(profiles) -> None:
    lifestyle = profiles["lifestyle"]  # 4:3
    photo = Image.new("RGB", (1200, 1000), RED)

    [asset] = await adapt_formats(_png(photo), [lifestyle], fill=FillStrategy.CROP)

    pixels = np.asarray(Image.open(io.BytesIO(asset.data)).convert("RGB")).astype(int)
    assert np.all(np.abs(pixels - RED) <= 8)
    assert asset.strategy == "crop" and asset.warnings == []


def test_crop_fill_keeps_the_subject_whole(profiles) -> None:
    photo = Image.new("RGB", (1200, 1000), (230, 230, 230))
    photo.paste(Image.new("RGB", (300, 300), RED), (0, 0))  # subject in the top-left corner

    canvas = render_format(photo, profiles["lifestyle"], fill="crop", subject=Box(0, 0, 0.25, 0.3)).image

    x0, y0, _, _ = _bbox_of(canvas, RED)
    assert (x0, y0) == (0, 0)  # the window slid towards the subject instead of cutting it


async def test_crop_fill_falls_back_to_blur_when_it_would_cut_too_much(profiles) -> None:
    portrait = _photo_with_corner_markers(600, 900)  # 2:3 into 4:3 would drop half the height

    [asset] = await adapt_formats(_png(portrait), [profiles["lifestyle"]], fill=FillStrategy.CROP)

    image = Image.open(io.BytesIO(asset.data)).convert("RGB")
    assert all(_has_color(image, color) for color in MARKERS)  # nothing was cropped
    assert asset.strategy == "blur"
    assert any("crop" in w for w in asset.warnings)


class StretchingEditor:
    """A faithful 'AI' that returns the input stretched to the requested aspect (1:1 by default)."""

    provider = "openrouter"
    default_model = "nano"

    def __init__(self, cost: float | None = 0.04) -> None:
        self.aspect_ratios: list[str | None] = []
        self.cost = cost

    async def edit(
        self, image, instruction, *, model_id=None, media_type="image/png", aspect_ratio=None
    ) -> GeneratedImage:
        self.aspect_ratios.append(aspect_ratio)
        source = Image.open(io.BytesIO(image)).convert("RGB")
        w, h = (int(p) for p in (aspect_ratio or "1:1").split(":"))
        long_side = 1024
        size = (long_side, round(long_side * h / w)) if w >= h else (round(long_side * w / h), long_side)
        return GeneratedImage(_png(source.resize(size)), "image/png", "openrouter", "nano", self.cost, 1.0)

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return 0.052 * n


@pytest.mark.parametrize(("profile_id", "ratio"), [("story", "9:16"), ("banner_hero", "21:9")])
async def test_outpaint_asks_for_the_format_aspect_and_keeps_the_scene_aligned(
    profiles, profile_id, ratio
) -> None:
    profile = profiles[profile_id]
    editor = StretchingEditor()
    photo = _photo_with_corner_markers()

    [asset] = await adapt_formats(_png(photo), [profile], fill=FillStrategy.OUTPAINT, editor=editor)

    assert editor.aspect_ratios == [ratio]
    expected = np.asarray(render_format(photo, profile, reserve_overlay=False).image).astype(int)
    actual = np.asarray(Image.open(io.BytesIO(asset.data)).convert("RGB")).astype(int)
    # The "AI" kept everything in place, so the result matches the rendered canvas: no ghost.
    assert np.mean(np.abs(actual - expected)) < 4


async def test_outpaint_without_a_provider_cost_charges_the_price_table_estimate(profiles) -> None:
    class Ledger:
        def __init__(self) -> None:
            self.entries: list = []

        def record(self, *, provider, model_id, cost_usd):
            self.entries.append((provider, model_id, cost_usd))

    ledger = Ledger()

    [asset] = await adapt_formats(
        _png(_photo_with_corner_markers()),
        [profiles["story"]],
        fill=FillStrategy.OUTPAINT,
        editor=StretchingEditor(cost=None),
        ledger=ledger,
    )

    assert asset.cost_usd == pytest.approx(0.052)
    assert ledger.entries == [("openrouter", "nano", pytest.approx(0.052))]


async def test_display_p3_input_is_converted_to_srgb_before_compositing(profiles, monkeypatch) -> None:
    from lookpress.web_media import adapt_formats as module

    seen: list[bool] = []

    def fake_to_srgb(image: Image.Image) -> Image.Image:
        seen.append(bool(image.info.get("icc_profile")))
        converted = Image.new(image.mode, image.size, (10, 200, 10))
        return converted

    monkeypatch.setattr(module, "to_srgb", fake_to_srgb)
    photo = Image.new("RGB", (400, 300), RED)
    buf = io.BytesIO()
    photo.save(buf, format="PNG", icc_profile=b"fake-p3-profile")

    [asset] = await adapt_formats(buf.getvalue(), [profiles["ig_post_1x1"]])

    assert seen and seen[0]  # converted at ingest, while the profile is still attached
    image = Image.open(io.BytesIO(asset.data))
    assert _has_color(image, (10, 200, 10)) and not _has_color(image, RED)


async def test_a_missing_logo_file_renders_without_logo_and_warns(profiles, tmp_path) -> None:
    brand = load_brand_kit().model_copy(update={"logo_path": tmp_path / "gone.png"})
    overlay = OverlayContent(headline="Hola", show_logo=True)

    [asset] = await adapt_formats(_png(_cutout()), [profiles["story"]], overlay=overlay, brand_kit=brand)

    assert asset.overlay_applied
    assert any("logo" in w for w in asset.warnings)


async def test_logo_only_overlay_without_a_logo_file_keeps_the_product_centered(profiles, tmp_path) -> None:
    brand = load_brand_kit().model_copy(update={"logo_path": None})

    [asset] = await adapt_formats(
        _png(_cutout()), [profiles["story"]], overlay=OverlayContent(show_logo=True), brand_kit=brand
    )
    [plain] = await adapt_formats(_png(_cutout()), [profiles["story"]])

    assert not asset.overlay_applied
    assert asset.data == plain.data
