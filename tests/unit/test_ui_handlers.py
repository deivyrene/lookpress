"""UI handlers are plain functions over an `AppContainer` wired with fake providers."""

from pathlib import Path

import pytest
from PIL import Image

from lookpress.app_factory import AppContainer, build_container
from lookpress.config import Settings
from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ModelInfo, ProviderError
from lookpress.ui import handlers

NANO = "openrouter::google/gemini-nano-banana-2.1"
FLUX = "openrouter::black-forest-labs/flux-3-image"


class FakeGenerator:
    def __init__(self, provider: str, png: bytes, price: float = 0.05, fail_models: tuple[str, ...] = ()):
        self.provider = provider
        self.png = png
        self.price = price
        self.fail_models = fail_models
        self.prompts: list[str] = []
        self.aspect_ratios: list[str | None] = []

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        self.prompts.append(request.prompt)
        self.aspect_ratios.append(request.aspect_ratio)
        if request.model_id in self.fail_models:
            raise ProviderError(self.provider, request.model_id, "content policy", retryable=False)
        return [GeneratedImage(self.png, "image/png", self.provider, request.model_id, self.price, 2.0)]

    async def list_models(self) -> list[ModelInfo]:
        return []

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return self.price * n


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    for key in ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(key, raising=False)
    return Settings(_env_file=tmp_path / "missing.env", data_dir=tmp_path / "data", daily_budget_usd=1.0)


@pytest.fixture
def generator(make_png) -> FakeGenerator:
    return FakeGenerator("openrouter", make_png(32, 32, "RGBA"), fail_models=("openai/gpt-image-2",))


@pytest.fixture
def container(settings: Settings, generator: FakeGenerator) -> AppContainer:
    return build_container(settings, generators={"openrouter": generator})


def test_model_choices_label_price_and_default_to_nano_banana(container: AppContainer) -> None:
    choices = handlers.model_choices(container)

    labels = dict((value, label) for label, value in choices)
    assert NANO in labels
    assert "$0.050" in labels[NANO]
    assert handlers.default_model_values(container) == [NANO]


def test_no_default_model_when_its_provider_is_missing(settings: Settings, generator) -> None:
    generator.provider = "xai"
    container = build_container(settings, generators={"xai": generator})

    assert handlers.default_model_values(container) == [handlers.model_choices(container)[0][1]]


def test_providers_notice_lists_missing_keys(container: AppContainer, settings: Settings) -> None:
    assert "stability" in handlers.providers_notice(container)
    empty = build_container(settings, generators={})
    assert "No AI providers" in handlers.providers_notice(empty)


def test_compose_prompt_applies_template_and_profile_rules(container: AppContainer) -> None:
    prompt = handlers.compose_prompt(container, "a fox", "illustration", "dtf")

    assert prompt.startswith("bold vector illustration of a fox")
    assert "no drop shadows" in prompt
    assert prompt.endswith("solid plain white background")
    assert handlers.compose_prompt(container, "a {weird} fox", None, "dtf").startswith("a {weird} fox")


def test_estimate_shows_cost_and_remaining_budget(container: AppContainer) -> None:
    text = handlers.estimate_markdown(container, "a fox", None, "dtf", [NANO, FLUX], 3)

    assert "$0.30" in text  # 2 models x 3 variants x $0.05
    assert "$1.00" in text  # remaining of the daily budget
    assert "6 image(s)" in text


def test_estimate_warns_when_over_budget_or_incomplete(container: AppContainer) -> None:
    assert "budget" in handlers.estimate_markdown(container, "a fox", None, "dtf", [NANO], 30).lower()
    assert "model" in handlers.estimate_markdown(container, "a fox", None, "dtf", [], 1).lower()


async def test_generate_shows_results_and_non_fatal_errors_and_saves_history(
    container: AppContainer, generator: FakeGenerator
) -> None:
    view = await handlers.generate(
        container, "a fox", "illustration", "dtf", [NANO, "openrouter::openai/gpt-image-2"], 2
    )

    assert len(view.items) == 2
    image, caption = view.items[0]
    assert isinstance(image, Image.Image)
    assert "gemini-nano-banana-2.1" in caption and "$0.050" in caption and "2.0s" in caption
    assert "content policy" in view.errors_markdown
    assert "gpt-image-2" in view.errors_markdown
    assert "$0.10" in view.summary_markdown
    assert len(view.variants) == 2
    assert generator.prompts[0].startswith("bold vector illustration of a fox")
    rows = container.history.rows()
    assert len(rows) == 2 and rows[0].profile_id == "dtf" and rows[0].template_id == "illustration"
    assert container.history.spend().spent_today_usd == pytest.approx(0.10)


async def test_generate_reports_budget_and_validation_problems_without_raising(
    container: AppContainer,
) -> None:
    over = await handlers.generate(container, "a fox", None, "dtf", [NANO], 30)
    empty = await handlers.generate(container, "  ", None, "dtf", [NANO], 1)

    assert over.items == [] and "budget" in over.errors_markdown.lower()
    assert empty.items == [] and "prompt" in empty.errors_markdown.lower()
    assert container.history.rows() == []


async def test_prepare_selected_variant_returns_file_report_and_mockups(container: AppContainer) -> None:
    view = await handlers.generate(container, "a fox", None, "dtf", [NANO], 2)

    prepared = await handlers.prepare(container, view.variants, 1, "dtf")

    assert Path(prepared.file_path).is_file()
    assert "dtf" in prepared.report_markdown
    assert "remove_background" in prepared.report_markdown  # skipped-step warning is shown
    assert [caption for _, caption in prepared.mockups] == [
        "T-shirt (white)",
        "T-shirt (black)",
        "T-shirt (red)",
    ]


async def test_prepare_without_selection_explains_what_to_do(container: AppContainer) -> None:
    prepared = await handlers.prepare(container, [], None, "dtf")

    assert prepared.file_path is None
    assert prepared.mockups == []
    assert "select" in prepared.report_markdown.lower()


async def test_gallery_lists_recent_variants_and_toggles_favorites(container: AppContainer) -> None:
    await handlers.generate(container, "a fox", None, "dtf", [NANO], 2)

    gallery = handlers.gallery_view(container, favorites_only=False)
    assert len(gallery.items) == 2
    assert Path(gallery.items[0][0]).is_file()

    message = handlers.toggle_favorite(container, gallery.variant_ids, 0)
    assert "favorite" in message.lower()
    favorites = handlers.gallery_view(container, favorites_only=True)
    assert favorites.variant_ids == [gallery.variant_ids[0]]
    assert "★" in favorites.items[0][1]

    assert "select" in handlers.toggle_favorite(container, gallery.variant_ids, None).lower()


async def test_history_table_and_budget(container: AppContainer) -> None:
    await handlers.generate(container, "a fox", None, "dtf", [NANO], 1)

    table = handlers.history_table(container)

    assert len(table) == 1
    row = dict(zip(handlers.HISTORY_HEADERS, table[0], strict=True))
    assert row["Prompt"].startswith("a fox")
    assert row["Profile"] == "dtf"
    assert row["Model"] == "openrouter / google/gemini-nano-banana-2.1"
    assert row["Cost (USD)"] == pytest.approx(0.05)
    assert row["Favorite"] == ""
    budget = handlers.budget_markdown(container)
    assert "$0.05" in budget and "$1.00" in budget and "$0.95" in budget


# --- review fixes ------------------------------------------------------------------------


def test_estimate_never_raises_on_a_whitespace_prompt(container: AppContainer) -> None:
    text = handlers.estimate_markdown(container, "   ", None, "dtf", [NANO], 1)

    assert "$0.05" in text


async def test_generate_sends_a_provider_supported_aspect_ratio(
    container: AppContainer, generator: FakeGenerator
) -> None:
    await handlers.generate(container, "a mug", None, "sublimation", [NANO], 1)

    assert generator.aspect_ratios == ["21:9"]  # sublimation is 17:7, unsupported by providers


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [("1:1", "1:1"), ("17:7", "21:9"), ("8:10", "4:5"), ("9:16", "9:16"), (None, None)],
)
def test_nearest_supported_aspect_ratio(ratio, expected) -> None:
    from lookpress.core.domain.generation import nearest_supported_aspect_ratio

    assert nearest_supported_aspect_ratio(ratio) == expected


async def test_summary_does_not_claim_history_when_nothing_was_saved(container: AppContainer) -> None:
    view = await handlers.generate(container, "a fox", None, "dtf", ["openrouter::openai/gpt-image-2"], 1)

    assert "history" not in view.summary_markdown
    assert container.history.rows() == []


async def test_gallery_caption_uses_local_time_like_history(
    container: AppContainer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    monkeypatch.setenv("TZ", "America/Santiago")
    time.tzset()
    try:
        await handlers.generate(container, "a fox", None, "dtf", [NANO], 1)
        caption = handlers.gallery_view(container, favorites_only=False).items[0][1]
        local = handlers.history_table(container)[0][0]
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()

    assert caption.endswith(local)


async def test_prepare_reports_budget_and_mockup_warnings(
    container: AppContainer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lookpress.printing import print_job

    def broken(*args, **kwargs):
        raise OSError("template unreadable")

    monkeypatch.setattr(print_job, "render_mockup", broken)
    view = await handlers.generate(container, "a fox", None, "dtf", [NANO], 1)

    prepared = await handlers.prepare(container, view.variants, 0, "dtf")

    assert prepared.file_path is not None
    assert "template unreadable" in prepared.report_markdown


async def test_container_closes_provider_clients(settings: Settings) -> None:
    class Closable(FakeGenerator):
        closed = False

        async def aclose(self) -> None:
            self.closed = True

    generator = Closable("openrouter", b"")
    container = build_container(settings, generators={"openrouter": generator})

    await container.aclose()

    assert generator.closed


async def test_container_also_closes_photo_editor_clients(settings: Settings) -> None:
    class ClosableEditor:
        provider = "openrouter"
        closed = False

        async def edit(self, image, instruction, *, model_id=None, media_type="image/png"):
            raise NotImplementedError

        async def aclose(self) -> None:
            self.closed = True

    editor = ClosableEditor()
    container = build_container(settings, generators={}, editors={"openrouter": editor})

    await container.aclose()

    assert editor.closed


def test_web_assets_ship_inside_the_package() -> None:
    import lookpress
    from lookpress.infrastructure.brand_kit_loader import DEFAULT_BRAND_KIT_PATH
    from lookpress.web_media.compose_overlay import DEFAULT_DISPLAY_FONT, DEFAULT_FONTS_DIR

    package_dir = Path(lookpress.__file__).resolve().parent
    assert DEFAULT_FONTS_DIR.is_relative_to(package_dir)
    assert (DEFAULT_FONTS_DIR / DEFAULT_DISPLAY_FONT).is_file()
    assert DEFAULT_BRAND_KIT_PATH.is_relative_to(package_dir) and DEFAULT_BRAND_KIT_PATH.is_file()
