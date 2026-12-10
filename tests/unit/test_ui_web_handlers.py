"""Web/Redes and Brand Kit handlers over an `AppContainer` wired with fakes (no paid calls)."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lookpress.app_factory import AppContainer, build_container
from lookpress.config import Settings
from lookpress.core.application.edit_from_photo import AI_FIDELITY_WARNING
from lookpress.core.domain.generation import GeneratedImage
from lookpress.ui import handlers
from lookpress.ui.handlers import BrandKitForm, WebSetForm
from lookpress.web_media.compose_overlay import OverlayContent

RED = (200, 30, 30)


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class FakeEditor:
    provider = "openrouter"
    default_model = "nano"

    def __init__(self) -> None:
        self.calls = 0
        self.instructions: list[str] = []

    async def edit(
        self, image, instruction, *, model_id=None, media_type="image/png", aspect_ratio=None
    ) -> GeneratedImage:
        self.calls += 1
        self.instructions.append(instruction)
        scene = _png(Image.new("RGB", (1200, 896), (60, 110, 60)))
        return GeneratedImage(scene, "image/png", "openrouter", "nano", 0.04, 1.0)

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return 0.05 * n


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    for key in ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(key, raising=False)
    return Settings(_env_file=tmp_path / "missing.env", data_dir=tmp_path / "data", daily_budget_usd=1.0)


@pytest.fixture
def editor() -> FakeEditor:
    return FakeEditor()


@pytest.fixture
def container(settings: Settings, editor: FakeEditor) -> AppContainer:
    return build_container(settings, generators={}, editors={"openrouter": editor})


@pytest.fixture
def photo(tmp_path: Path) -> str:
    image = Image.new("RGB", (400, 500), (225, 225, 225))
    image.paste(Image.new("RGB", (200, 300), RED), (100, 100))
    path = tmp_path / "tee.png"
    path.write_bytes(_png(image))
    return str(path)


def _form(**overrides) -> WebSetForm:
    values = {"name": "Polera café", "formats": ["ecommerce", "story"]} | overrides
    return WebSetForm(**values)


# --- Web/Redes -------------------------------------------------------------------------


def test_format_choices_offer_every_web_profile_but_lifestyle(container: AppContainer) -> None:
    choices = dict((value, label) for label, value in handlers.web_format_choices(container))

    # lifestyle and on-model are requested through their own fields
    assert set(choices) == {"ecommerce", "ig_post_4x5", "ig_post_1x1", "story", "banner_hero"}
    assert "4:5" in choices["ig_post_4x5"] and "Story" in choices["story"]


def test_estimate_shows_cost_and_remaining_budget(container: AppContainer) -> None:
    free = handlers.web_estimate_markdown(container, _form())
    with_scene = handlers.web_estimate_markdown(container, _form(lifestyle_scene="in a cafe"))

    assert "$0.00" in free and "$1.00" in free
    assert "$0.05" in with_scene
    assert "format" in handlers.web_estimate_markdown(container, _form(formats=[])).lower()


def test_estimate_warns_when_over_budget(settings: Settings, editor: FakeEditor) -> None:
    poor = build_container(
        settings.model_copy(update={"daily_budget_usd": 0.01}), generators={}, editors={"openrouter": editor}
    )

    assert "exceeds" in handlers.web_estimate_markdown(poor, _form(lifestyle_scene="cafe")).lower()


async def test_generate_returns_labeled_outputs_zip_and_saves_history(
    container: AppContainer, photo: str
) -> None:
    view = await handlers.generate_web_set(container, photo, _form())

    assert [label for _, label in view.items] == [
        handlers.web_format_label(container, "ecommerce"),
        handlers.web_format_label(container, "story"),
    ]
    assert all(Path(path).is_file() for path, _ in view.items)
    assert view.zip_path is not None
    with zipfile.ZipFile(view.zip_path) as archive:
        assert sorted(archive.namelist()) == ["Polera-cafe-ecommerce.jpg", "Polera-cafe-story.jpg"]
    assert set(view.files) == {path for path, _ in view.items} | {view.zip_path}
    assert "$0.00" in view.summary_markdown and "history" in view.summary_markdown.lower()
    assert "background remover" in view.warnings_markdown  # no Stability: photo used as is
    assert view.errors_markdown == ""
    assert {r.profile_id for r in container.history.rows()} == {"ecommerce", "story"}


async def test_lifestyle_outputs_carry_a_prominent_fidelity_warning(
    container: AppContainer, photo: str, editor: FakeEditor
) -> None:
    view = await handlers.generate_web_set(container, photo, _form(lifestyle_scene="sobre un mesón de café"))

    assert editor.calls == 1
    assert handlers.web_format_label(container, "lifestyle") in [label for _, label in view.items]
    assert "⚠️" in view.warnings_markdown and AI_FIDELITY_WARNING in view.warnings_markdown
    assert "$0.04" in view.summary_markdown


def test_estimate_includes_the_on_model_edit(container: AppContainer) -> None:
    assert "$0.05" in handlers.web_estimate_markdown(container, _form(on_model=True))


async def test_on_model_photo_is_generated_from_the_checkbox(
    container: AppContainer, photo: str, editor: FakeEditor
) -> None:
    view = await handlers.generate_web_set(
        container, photo, _form(formats=[], on_model=True, model_description="  a woman in her 30s ")
    )

    assert editor.calls == 1
    assert "a woman in her 30s" in editor.instructions[0]
    assert [label for _, label in view.items] == ["On-model photo (AI) · Front, relaxed arms"]
    assert AI_FIDELITY_WARNING in view.warnings_markdown
    assert "$0.04" in view.summary_markdown
    assert {r.profile_id for r in container.history.rows()} == {"on_model"}


async def test_blank_model_description_falls_back_to_the_neutral_model(
    container: AppContainer, photo: str, editor: FakeEditor
) -> None:
    await handlers.generate_web_set(container, photo, _form(formats=[], on_model=True))

    assert "an adult model" in editor.instructions[0]


async def test_overlay_fields_use_the_active_brand_kit(container: AppContainer, photo: str) -> None:
    form = _form(formats=["story"], headline="Café y gatos", price="$14.990", cta="Comprar")
    yellow = container.brand_kit.model_copy(update={"colors": ["#0000FF", "#00FF00", "#FFFF00"]})
    container.brand_kits.save(yellow)

    view = await handlers.generate_web_set(container, photo, form)

    [(path, _)] = view.items
    pixels = np.asarray(Image.open(path).convert("RGB")).astype(int)
    assert np.any((pixels[..., 0] > 243) & (pixels[..., 1] > 243) & (pixels[..., 2] < 30))


async def test_generate_reports_problems_without_raising(container: AppContainer, photo: str) -> None:
    no_photo = await handlers.generate_web_set(container, None, _form())
    no_formats = await handlers.generate_web_set(container, photo, _form(formats=[]))
    base_without_scene = await handlers.generate_web_set(container, photo, _form(social_base="lifestyle"))

    assert no_photo.items == [] and "photo" in no_photo.errors_markdown.lower()
    assert no_formats.items == [] and "format" in no_formats.errors_markdown.lower()
    assert base_without_scene.items == [] and "⚠️" in base_without_scene.errors_markdown
    assert container.history.rows() == []


async def test_generate_refuses_over_budget(settings: Settings, editor: FakeEditor, photo: str) -> None:
    poor = build_container(
        settings.model_copy(update={"daily_budget_usd": 0.01}), generators={}, editors={"openrouter": editor}
    )

    view = await handlers.generate_web_set(poor, photo, _form(lifestyle_scene="cafe"))

    assert view.items == [] and "budget" in view.errors_markdown.lower()
    assert editor.calls == 0


def test_normalize_color_accepts_hex_and_css_rgb() -> None:
    assert handlers.normalize_color("#abc") == "#AABBCC"
    assert handlers.normalize_color("#3b2a20") == "#3B2A20"
    assert handlers.normalize_color("rgba(59, 42.4, 32, 1)") == "#3B2A20"
    assert handlers.normalize_color("") is None
    with pytest.raises(ValueError):
        handlers.normalize_color("blue-ish")


# --- Brand Kit -------------------------------------------------------------------------


def test_font_choices_list_the_bundled_fonts() -> None:
    assert {"LilitaOne-Regular.ttf", "Poppins-SemiBold.ttf"} <= set(handlers.font_choices())


def test_brand_kit_form_reflects_the_active_kit(container: AppContainer) -> None:
    form = handlers.brand_kit_form(container)

    assert form.name == "Lookpress Studio"
    assert (form.primary, form.accent, form.light) == ("#1C1C1E", "#D9468F", "#F7F7F5")
    assert (form.display_font, form.body_font) == ("LilitaOne-Regular.ttf", "Poppins-SemiBold.ttf")
    assert form.tone == "clean, modern apparel"
    assert form.logo_path is None


def test_preview_renders_a_sample_overlay_on_a_neutral_canvas(container: AppContainer) -> None:
    form = handlers.brand_kit_form(container)
    pink = BrandKitForm(**{**form.__dict__, "light": "#FF00FF"})

    image, message = handlers.brand_preview(container, pink)

    assert isinstance(image, Image.Image) and message == ""
    assert np.any(np.all(np.asarray(image.convert("RGB")) == (255, 0, 255), axis=-1))


def test_preview_explains_invalid_input(container: AppContainer) -> None:
    form = handlers.brand_kit_form(container)

    image, message = handlers.brand_preview(container, BrandKitForm(**{**form.__dict__, "primary": "nope"}))

    assert image is None and "⚠️" in message


def test_save_stores_the_kit_and_logo_under_the_data_dir(
    container: AppContainer, settings: Settings, tmp_path: Path
) -> None:
    upload = tmp_path / "upload.png"
    upload.write_bytes(_png(Image.new("RGBA", (60, 30), (10, 20, 30, 255))))
    form = BrandKitForm(
        name="Studio Two",
        primary="#111111",
        accent="#222222",
        light="#EEEEEE",
        display_font="Poppins-SemiBold.ttf",
        body_font="LilitaOne-Regular.ttf",
        tone="cozy",
        logo_path=str(upload),
    )

    extra_palette = container.brand_kit.colors[3:]

    message = handlers.save_brand_kit(container, form)

    assert "✅" in message
    kit = container.brand_kit
    assert kit.name == "Studio Two" and kit.colors[:3] == ["#111111", "#222222", "#EEEEEE"]
    assert kit.colors[3:] == extra_palette  # the form edits the three roles; the rest of the palette stays
    assert kit.fonts == ["Poppins-SemiBold.ttf", "LilitaOne-Regular.ttf"] and kit.tone == "cozy"
    assert kit.logo_path is not None and kit.logo_path.is_relative_to(settings.data_dir.resolve())
    reopened = build_container(settings, generators={}, editors={})
    assert reopened.brand_kit == kit
    assert handlers.brand_kit_form(container).logo_path == str(kit.logo_path)
    # saving again with the stored logo keeps it as is
    assert "✅" in handlers.save_brand_kit(container, handlers.brand_kit_form(container))
    assert container.brand_kit.logo_path == kit.logo_path


def test_save_rejects_invalid_kits_and_keeps_the_previous_one(container: AppContainer) -> None:
    form = handlers.brand_kit_form(container)

    message = handlers.save_brand_kit(container, BrandKitForm(**{**form.__dict__, "name": "  "}))

    assert "⚠️" in message and container.brand_kit.name == "Lookpress Studio"


def test_logo_only_overlay_without_a_logo_reserves_no_band(container: AppContainer) -> None:
    no_logo = container.brand_kit.model_copy(update={"logo_path": None})

    assert _form(show_logo=True).overlay(no_logo) is None
    assert "logo" in (_form(show_logo=True).overlay_notice(no_logo) or "").lower()
    assert _form(show_logo=True, headline="Hola").overlay(no_logo) == OverlayContent(headline="Hola")
    assert _form(headline="Hola").overlay_notice(no_logo) is None
    assert _form().overlay(no_logo) is None


async def test_logo_only_request_without_a_logo_tells_the_user(container: AppContainer, photo: str) -> None:
    container.brand_kits.save(container.brand_kit.model_copy(update={"logo_path": None}))

    view = await handlers.generate_web_set(container, photo, _form(formats=["story"], show_logo=True))

    assert view.items and view.errors_markdown == ""
    assert "logo" in view.warnings_markdown.lower()


def test_form_treats_none_text_fields_from_gradio_as_empty() -> None:
    # Gradio sends None for untouched textboxes on some events; it must not crash the estimate.
    form = WebSetForm(
        name=None, lifestyle_scene=None, background=None, headline=None, price=None, cta=None, promo=None
    )

    assert form.overlay(None) is None
    assert form.lifestyle_scene == ""
    assert form.name == "product"


def test_form_treats_a_none_model_description_and_scene_as_empty() -> None:
    form = WebSetForm(model_description=None, on_model_scene=None)

    assert form.model_description == "" and form.on_model_scene == ""


async def test_on_model_scene_from_the_form_reaches_the_edit(
    container: AppContainer, photo: str, editor: FakeEditor
) -> None:
    await handlers.generate_web_set(
        container,
        photo,
        _form(formats=[], on_model=True, background_preset="custom", on_model_scene=" loft industrial gris "),
    )

    assert "loft industrial gris" in editor.instructions[0]


def test_the_request_passes_the_raw_model_description_through(container: AppContainer) -> None:
    request = handlers._web_request(container, _form(on_model=True, model_description="  "), b"", "image/png")

    assert request.model_description.strip() == ""  # the fallback lives in build_edit_instruction only


async def test_a_set_with_no_output_is_reported_as_an_error(settings: Settings, photo: str) -> None:
    from lookpress.core.domain.generation import ProviderError

    class Failing(FakeEditor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            raise ProviderError("openrouter", "nano", "HTTP 400", retryable=False)

    failing = build_container(settings, generators={}, editors={"openrouter": Failing()})

    view = await handlers.generate_web_set(failing, photo, _form(formats=[], on_model=True))

    assert view.items == []
    assert "HTTP 400" in view.errors_markdown


def test_pose_choices_are_english_labels_with_front_first() -> None:
    choices = handlers.pose_choices()

    assert choices[0] == ("Front, relaxed arms", "front")
    assert ("Hands in pockets", "hands_in_pockets") in choices
    assert ("Back, relaxed arms", "back") in choices
    assert ("Back, looking over shoulder", "back_over_shoulder") in choices


async def test_each_pose_is_labeled_in_the_gallery(
    container: AppContainer, photo: str, editor: FakeEditor
) -> None:
    view = await handlers.generate_web_set(
        container, photo, _form(formats=[], on_model=True, poses=["front", "walking"])
    )

    assert editor.calls == 2
    assert [label for _, label in view.items] == [
        "On-model photo (AI) · Front, relaxed arms",
        "On-model photo (AI) · Walking toward camera",
    ]
    with zipfile.ZipFile(view.zip_path) as archive:
        assert any("on_model_walking" in n for n in archive.namelist())


def test_estimate_counts_every_pose(container: AppContainer) -> None:
    form = _form(formats=[], on_model=True, poses=["front", "walking", "three_quarter"])

    assert "$0.15" in handlers.web_estimate_markdown(container, form)


def test_no_pose_selected_falls_back_to_the_front_pose() -> None:
    assert WebSetForm(on_model=True, poses=None).poses == ()


def test_background_choices_are_english_labels_with_studio_white_first() -> None:
    choices = handlers.background_choices()

    assert choices[0] == ("Studio white", "studio_white")
    assert ("Custom", "custom") in choices


def test_the_scene_box_is_only_editable_for_a_custom_on_model_background() -> None:
    assert handlers.custom_scene_enabled(True, "custom") is True
    assert handlers.custom_scene_enabled(True, "cafe") is False
    assert handlers.custom_scene_enabled(False, "custom") is False


async def test_background_and_grain_reach_the_request(container: AppContainer) -> None:
    form = _form(on_model=True, background_preset="brick", film_grain=False)

    request = handlers._web_request(container, form, b"", "image/png")

    assert request.background_preset == "brick" and request.film_grain is False


def test_form_defaults_to_studio_white_with_grain() -> None:
    form = WebSetForm(background_preset=None)

    assert form.background_preset == "studio_white" and form.film_grain is True


async def test_a_set_with_no_output_shows_the_cost_already_charged(
    container: AppContainer, photo: str, monkeypatch
) -> None:
    from lookpress.web_media import web_set as module

    async def broken(base, profiles, **kwargs):
        raise ValueError("bad image")

    monkeypatch.setattr(module, "adapt_formats", broken)

    view = await handlers.generate_web_set(container, photo, _form(formats=[], on_model=True))

    assert view.items == []
    assert "bad image" in view.errors_markdown and "$0.04" in view.errors_markdown


def test_output_labels_name_the_pose_of_any_on_model_key(container: AppContainer) -> None:
    assert handlers.web_format_label(container, "on_model_front") == (
        "On-model photo (AI) · Front, relaxed arms"
    )
    assert handlers.web_format_label(container, "on_model") == "On-model photo (AI)"
