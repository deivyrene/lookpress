from pathlib import Path

import pytest

from lookpress.app_factory import DEFAULT_MODEL, build_container, build_marketing
from lookpress.config import Settings

_KEYS = ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY")


@pytest.fixture
def settings_factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)

    def make(**keys: str) -> Settings:
        for name, value in keys.items():
            monkeypatch.setenv(name, value)
        return Settings(_env_file=tmp_path / "missing.env", data_dir=tmp_path / "data")

    return make


def test_builds_without_any_key(settings_factory) -> None:
    container = build_container(settings_factory())

    assert container.generators == {}
    assert container.model_options() == []
    assert container.missing_providers() == ["fal", "openrouter", "stability", "xai"]
    assert container.background_remover is None
    assert container.upscaler is None
    assert container.settings.database_path.exists()


def test_wires_configured_providers_and_stability_post_processing(settings_factory) -> None:
    container = build_container(settings_factory(OPENROUTER_API_KEY="x", STABILITY_API_KEY="y"))

    assert set(container.generators) == {"openrouter", "stability"}
    assert container.background_remover is container.generators["stability"]
    assert container.upscaler is container.generators["stability"]
    assert container.missing_providers() == ["fal", "xai"]


def test_model_options_come_from_static_catalogs_with_prices(settings_factory) -> None:
    container = build_container(settings_factory(OPENROUTER_API_KEY="x", STABILITY_API_KEY="y"))

    options = container.model_options()
    by_key = {(o.selection.provider, o.selection.model_id): o for o in options}
    default_key = (DEFAULT_MODEL.provider, DEFAULT_MODEL.model_id)

    assert by_key[default_key].price_per_image_usd == pytest.approx(0.052)
    assert ("stability", "stable-image-core") in by_key
    # post-processing operations are not generation models
    assert ("stability", "remove-background") not in by_key
    assert all(o.selection.provider in {"openrouter", "stability"} for o in options)


def test_exposes_print_profiles_and_templates(settings_factory) -> None:
    container = build_container(settings_factory())

    assert [p.id for p in container.print_profiles()] == ["dtf", "screen_print", "sublimation"]
    assert container.templates
    assert all("{subject}" in t.template for t in container.templates.values())


def test_injected_generators_override_the_factory(settings_factory) -> None:
    class Fake:
        provider = "fake"

    fake = Fake()
    container = build_container(settings_factory(), generators={"fake": fake})

    assert container.generators == {"fake": fake}


def test_without_openrouter_there_is_no_photo_editor(settings_factory) -> None:
    container = build_container(settings_factory(STABILITY_API_KEY="y"))

    assert container.image_editors == {}
    assert container.edit_from_photo.providers == []


def test_wires_the_openrouter_photo_editor(settings_factory) -> None:
    from lookpress.infrastructure.providers.openrouter import OpenRouterImageEditor

    container = build_container(settings_factory(OPENROUTER_API_KEY="x"))

    assert isinstance(container.image_editors["openrouter"], OpenRouterImageEditor)
    assert container.edit_from_photo.providers == ["openrouter"]
    assert container.edit_from_photo.estimate("openrouter", None) == pytest.approx(0.052)


def test_injected_editors_override_the_factory(settings_factory) -> None:
    class FakeEditor:
        provider = "fake"

    editor = FakeEditor()
    container = build_container(settings_factory(OPENROUTER_API_KEY="x"), editors={"fake": editor})

    assert container.image_editors == {"fake": editor}


def test_exposes_web_profiles(settings_factory) -> None:
    container = build_container(settings_factory())

    assert [p.id for p in container.web_profiles()] == [
        "banner_hero",
        "ecommerce",
        "ig_post_1x1",
        "ig_post_4x5",
        "lifestyle",
        "on_model",
        "story",
    ]


def test_loads_the_default_brand_kit_by_default(settings_factory) -> None:
    container = build_container(settings_factory())

    assert container.brand_kit.name == "Lookpress Studio"


def test_brand_kit_path_is_configurable(settings_factory, tmp_path: Path) -> None:
    kit = tmp_path / "kit.yaml"
    kit.write_text("name: Other\n", encoding="utf-8")
    settings = settings_factory().model_copy(update={"brand_kit_path": kit})

    assert build_container(settings).brand_kit.name == "Other"


async def test_build_web_set_runs_locally_without_any_key(settings_factory, make_png) -> None:
    from lookpress.web_media.web_set import WebSetRequest

    container = build_container(settings_factory())

    result = await container.build_web_set(
        WebSetRequest(photo=make_png(40, 50), formats=("ecommerce", "story"))
    )

    assert [a.profile_id for a in result.assets] == ["ecommerce", "story"]
    assert {r.profile_id for r in container.history.rows()} == {"ecommerce", "story"}
    assert all(container.storage.path(ref).is_file() for ref in result.files.values())


async def test_marketing_runs_on_the_fal_nano_banana_pro_editor(settings_factory) -> None:
    from lookpress.infrastructure.providers.fal import NANO_BANANA_PRO_EDIT, FalImageEditor

    marketing = build_marketing(settings_factory(FAL_KEY="k"))

    assert isinstance(marketing.editor, FalImageEditor)
    assert marketing.editor.estimate_cost(NANO_BANANA_PRO_EDIT) == pytest.approx(0.15)
    await marketing.aclose()


def test_marketing_needs_the_fal_key(settings_factory) -> None:
    with pytest.raises(ValueError, match="FAL_KEY"):
        build_marketing(settings_factory())
