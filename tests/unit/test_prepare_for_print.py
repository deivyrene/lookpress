import io

import numpy as np
import pytest
from PIL import Image

from lookpress.core.domain import OutputProfile
from lookpress.core.domain.generation import GeneratedImage
from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.printing.prepare_for_print import (
    PrintOptions,
    harden_alpha,
    prepare_for_print,
    reduce_palette,
    remove_specks,
    soft_alpha_ratio,
    validate_against_profile,
)


def _png(image: Image.Image, dpi: int | None = None) -> bytes:
    buf = io.BytesIO()
    kwargs = {"dpi": (dpi, dpi)} if dpi else {}
    image.save(buf, format="PNG", **kwargs)
    return buf.getvalue()


def _open(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def _rgba_with_alpha(alpha: np.ndarray) -> Image.Image:
    h, w = alpha.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 200
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


def _design_on_white(size: int = 64) -> Image.Image:
    """A red square centered on a white background, like a generator output."""
    image = Image.new("RGB", (size, size), "white")
    q = size // 4
    image.paste((220, 20, 20), (q, q, size - q, size - q))
    return image


@pytest.fixture(scope="module")
def profiles():
    return load_profile_registry()


@pytest.fixture
def dtf(profiles) -> OutputProfile:
    return profiles.get("dtf")


@pytest.fixture
def sublimation(profiles) -> OutputProfile:
    return profiles.get("sublimation")


class FakeRemover:
    """Turns white pixels transparent and leaves a soft 1px fringe, like Stability's remove-bg."""

    provider = "fake"

    def __init__(self) -> None:
        self.calls = 0

    async def remove_background(self, image: bytes) -> GeneratedImage:
        self.calls += 1
        rgb = np.asarray(_open(image).convert("RGB"))
        alpha = np.where(rgb.min(axis=2) > 240, 0, 255).astype(np.uint8)
        # Soft fringe: transparent pixels next to opaque ones get alpha 100.
        padded = np.pad(alpha, 1)
        neighbour = np.maximum.reduce(
            [padded[1:-1, :-2], padded[1:-1, 2:], padded[:-2, 1:-1], padded[2:, 1:-1]]
        )
        alpha = np.where((alpha == 0) & (neighbour == 255), 100, alpha).astype(np.uint8)
        rgba = np.dstack([rgb, alpha])
        return GeneratedImage(_png(Image.fromarray(rgba, "RGBA")), "image/png", "fake", "rmbg", 0.02, 0.1)


class FakeUpscaler:
    """Scales by `factor`; optionally drops the alpha channel like some upscalers do."""

    provider = "fake"

    def __init__(self, factor: int = 4, drop_alpha: bool = False) -> None:
        self.factor = factor
        self.drop_alpha = drop_alpha
        self.calls = 0

    async def upscale(self, image: bytes, *, prompt: str | None = None) -> GeneratedImage:
        self.calls += 1
        source = _open(image)
        out = source.resize((source.width * self.factor, source.height * self.factor), Image.NEAREST)
        if self.drop_alpha:
            out = out.convert("RGB")
        return GeneratedImage(_png(out), "image/png", "fake", "upscale", 0.25, 0.1)


# --- pure image operations -------------------------------------------------------------


def test_soft_alpha_ratio_counts_semi_transparent_over_visible_pixels():
    alpha = np.array([[0, 0, 255, 255], [128, 10, 255, 255]], dtype=np.uint8)

    assert soft_alpha_ratio(_rgba_with_alpha(alpha)) == pytest.approx(2 / 6)


def test_soft_alpha_ratio_is_zero_without_alpha_channel():
    assert soft_alpha_ratio(Image.new("RGB", (4, 4))) == 0.0


def test_harden_alpha_thresholds_to_fully_opaque_or_transparent():
    alpha = np.array([[0, 60, 127, 128, 200, 255]], dtype=np.uint8)

    hardened = np.asarray(harden_alpha(_rgba_with_alpha(alpha), threshold=128))[..., 3]

    assert hardened.tolist() == [[0, 0, 0, 255, 255, 255]]


def test_harden_alpha_clears_color_of_transparent_pixels():
    alpha = np.array([[0, 255]], dtype=np.uint8)

    hardened = np.asarray(harden_alpha(_rgba_with_alpha(alpha)))

    assert hardened[0, 0].tolist() == [0, 0, 0, 0]
    assert hardened[0, 1].tolist() == [200, 0, 0, 255]


def test_remove_specks_drops_isolated_pixels_but_keeps_lines_and_shapes():
    alpha = np.zeros((12, 12), dtype=np.uint8)
    alpha[1, 10] = 255  # isolated speck
    alpha[5, 1:8] = 255  # 1px line
    alpha[8:11, 8:11] = 255  # block

    cleaned, removed = remove_specks(_rgba_with_alpha(alpha))
    out = np.asarray(cleaned)[..., 3]

    assert removed == 1
    assert out[1, 10] == 0
    assert (out[5, 2:7] == 255).all()
    assert (out[8:11, 8:11] == 255).all()


# --- validation ------------------------------------------------------------------------


def test_validate_accepts_a_compliant_dtf_png(dtf):
    alpha = np.full((4500, 10), 255, dtype=np.uint8)
    alpha[:, 0] = 0
    image = _rgba_with_alpha(alpha)

    report = validate_against_profile(_png(image, dpi=300), dtf)

    assert report.ok, report.issues
    assert report.long_side_px == 4500
    assert report.dpi == 300


def test_validate_reports_every_dtf_violation(dtf):
    alpha = np.full((100, 100), 255, dtype=np.uint8)
    alpha[0, 0] = 50
    report = validate_against_profile(_png(_rgba_with_alpha(alpha), dpi=72), dtf)

    codes = {issue.code for issue in report.issues}
    assert not report.ok
    assert codes == {"min_size", "dpi", "semi_transparent"}
    assert report.semi_transparent_px == 1


def test_validate_flags_missing_alpha_when_transparency_required(dtf):
    report = validate_against_profile(_png(Image.new("RGB", (4500, 4500)), dpi=300), dtf)

    assert {i.code for i in report.issues} == {"color_mode", "transparency"}


def test_validate_flags_wrong_format(dtf):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="JPEG")

    report = validate_against_profile(buf.getvalue(), dtf)

    assert "format" in {i.code for i in report.issues}


def test_validate_requires_exact_size_and_no_alpha_for_sublimation(sublimation):
    report = validate_against_profile(_png(Image.new("RGBA", (2550, 1000)), dpi=300), sublimation)

    assert {i.code for i in report.issues} == {"size", "color_mode", "transparency"}


def test_validate_accepts_in_memory_image_without_format(sublimation):
    image = Image.new("RGB", (2550, 1050), "white")
    image.info["dpi"] = (300, 300)

    assert validate_against_profile(image, sublimation).ok


# --- pipeline --------------------------------------------------------------------------


async def test_dtf_pipeline_produces_a_print_ready_png(dtf):
    remover, upscaler = FakeRemover(), FakeUpscaler(factor=4)
    options = PrintOptions(max_upscale_passes=1)

    result = await prepare_for_print(
        _png(_design_on_white(64)), dtf, background_remover=remover, upscaler=upscaler, options=options
    )

    out = _open(result.data)
    assert result.report.ok, result.report.issues
    assert out.format == "PNG" and out.mode == "RGBA"
    assert max(out.size) >= 4500
    assert round(out.info["dpi"][0]) == 300
    assert set(np.unique(np.asarray(out)[..., 3]).tolist()) <= {0, 255}
    assert remover.calls == 1 and upscaler.calls == 1
    assert result.cost_usd == pytest.approx(0.27)
    assert result.steps == ["remove_background", "upscale", "harden_alpha", "set_dpi", "validate"]
    assert result.media_type == "image/png"


async def test_pipeline_reports_soft_alpha_before_hardening(dtf):
    result = await prepare_for_print(
        _png(_design_on_white(64)), dtf, background_remover=FakeRemover(), upscaler=FakeUpscaler()
    )

    assert result.soft_alpha_ratio > 0
    assert result.report.semi_transparent_px == 0


async def test_pipeline_warns_when_design_depends_on_soft_transparency(dtf):
    soft = _rgba_with_alpha(np.full((64, 64), 120, dtype=np.uint8))

    result = await prepare_for_print(
        _png(soft), dtf, upscaler=FakeUpscaler(), options=PrintOptions(soft_alpha_warning_ratio=0.1)
    )

    assert any("soft transparency" in w for w in result.warnings)


async def test_upscale_finishes_with_lanczos_when_provider_falls_short(dtf):
    upscaler = FakeUpscaler(factor=2)

    result = await prepare_for_print(
        _png(_rgba_with_alpha(np.full((100, 50), 255, dtype=np.uint8))),
        dtf,
        upscaler=upscaler,
        options=PrintOptions(max_upscale_passes=1),
    )

    assert upscaler.calls == 1
    assert (result.width, result.height) == (2250, 4500)
    assert any("resampled" in w for w in result.warnings)


async def test_upscale_without_provider_resamples_locally(dtf):
    result = await prepare_for_print(_png(_rgba_with_alpha(np.full((90, 90), 255, dtype=np.uint8))), dtf)

    assert result.width == 4500
    assert any("no upscaler" in w for w in result.warnings)


async def test_upscale_keeps_alpha_when_provider_drops_it(dtf):
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[16:48, 16:48] = 255

    result = await prepare_for_print(
        _png(_rgba_with_alpha(alpha)), dtf, upscaler=FakeUpscaler(factor=4, drop_alpha=True)
    )

    out = np.asarray(_open(result.data))
    assert out[0, 0, 3] == 0
    assert out[out.shape[0] // 2, out.shape[1] // 2, 3] == 255


async def test_upscale_is_skipped_when_image_is_already_large_enough(dtf):
    upscaler = FakeUpscaler()

    await prepare_for_print(
        _png(_rgba_with_alpha(np.full((4500, 20), 255, dtype=np.uint8))), dtf, upscaler=upscaler
    )

    assert upscaler.calls == 0


async def test_remove_background_step_without_port_is_skipped_with_warning(dtf):
    result = await prepare_for_print(_png(_design_on_white(64)), dtf)

    assert "remove_background" not in result.steps
    assert any("background remover" in w for w in result.warnings)


async def test_sublimation_is_flattened_on_white_and_resized_to_profile(sublimation):
    design = Image.new("RGBA", (340, 140), (0, 0, 255, 0))
    design.paste((0, 0, 255, 255), (0, 0, 170, 140))

    result = await prepare_for_print(_png(design), sublimation)

    out = _open(result.data)
    assert result.report.ok, result.report.issues
    assert out.mode == "RGB" and out.size == (2550, 1050)
    assert out.getpixel((2500, 500)) == (255, 255, 255)
    assert out.getpixel((10, 500)) == (0, 0, 255)


async def test_unknown_post_process_step_is_reported(dtf):
    profile = dtf.model_copy(update={"post_process": ["sparkle", "set_dpi"]})

    result = await prepare_for_print(_png(Image.new("RGBA", (10, 10))), profile)

    assert any("sparkle" in w for w in result.warnings)
    assert result.steps == ["set_dpi"]


async def test_report_is_always_attached_even_without_validate_step(dtf):
    profile = dtf.model_copy(update={"post_process": []})

    result = await prepare_for_print(_png(Image.new("RGBA", (10, 10))), profile)

    assert not result.report.ok


async def test_provider_costs_are_recorded_in_the_ledger(dtf):
    class Ledger:
        def __init__(self) -> None:
            self.entries: list[tuple[str, str, float]] = []

        def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
            self.entries.append((provider, model_id, cost_usd))

    ledger = Ledger()

    await prepare_for_print(
        _png(_design_on_white(64)),
        dtf,
        background_remover=FakeRemover(),
        upscaler=FakeUpscaler(),
        ledger=ledger,
        options=PrintOptions(max_upscale_passes=1),
    )

    assert ledger.entries == [("fake", "rmbg", 0.02), ("fake", "upscale", 0.25)]


# --- review fixes ----------------------------------------------------------------------


def test_validate_flags_dtf_without_any_transparent_pixel(dtf):
    """An opaque rectangle (e.g. bg removal skipped) has an alpha channel but nothing to cut."""
    image = _rgba_with_alpha(np.full((4500, 10), 255, dtype=np.uint8))

    report = validate_against_profile(_png(image, dpi=300), dtf)

    assert {i.code for i in report.issues} == {"transparency"}


async def test_skipped_background_removal_warns_about_an_opaque_rectangle(dtf):
    result = await prepare_for_print(_png(_design_on_white(64)), dtf)

    assert any("opaque" in w for w in result.warnings)
    assert "transparency" in {i.code for i in result.report.issues}


async def test_upscale_provider_error_falls_back_to_lanczos(dtf):
    from lookpress.core.domain.generation import ProviderError

    class FailingUpscaler:
        provider = "fake"

        async def upscale(self, image: bytes, *, prompt: str | None = None) -> GeneratedImage:
            raise ProviderError("fake", "upscale", "HTTP 500: boom", retryable=True)

    result = await prepare_for_print(
        _png(_rgba_with_alpha(np.full((90, 90), 255, dtype=np.uint8))), dtf, upscaler=FailingUpscaler()
    )

    assert result.width == 4500
    assert "upscale" in result.steps
    assert any("upscale failed" in w and "boom" in w for w in result.warnings)


def test_reduce_palette_ignores_transparent_pixels():
    rgba = np.zeros((40, 40, 4), dtype=np.uint8)  # left half fully transparent (0, 0, 0, 0)
    inks = [(230, 30, 30), (30, 200, 30), (30, 30, 230), (240, 220, 20)]
    for i, ink in enumerate(inks):
        rgba[i * 10 : (i + 1) * 10, 20:, :3] = ink
        rgba[i * 10 : (i + 1) * 10, 20:, 3] = 255

    out = np.asarray(reduce_palette(Image.fromarray(rgba, "RGBA"), 4))

    opaque = out[..., 3] == 255
    colors = {tuple(c) for c in out[opaque][:, :3].tolist()}
    assert len(colors) == 4  # no ink wasted on the transparent black
    assert (out[..., 3] == rgba[..., 3]).all()


async def test_cpu_bound_steps_run_off_the_event_loop(dtf, monkeypatch):
    import threading

    from lookpress.printing import prepare_for_print as module

    threads: list[int] = []
    original = module.harden_alpha

    def spy(image, threshold=128):
        threads.append(threading.get_ident())
        return original(image, threshold)

    monkeypatch.setattr(module, "harden_alpha", spy)

    await prepare_for_print(_png(_rgba_with_alpha(np.full((90, 90), 255, dtype=np.uint8))), dtf)

    assert threads and threads[0] != threading.get_ident()
