import pytest

from lookpress.core.application.edit_from_photo import ON_MODEL_DEFAULT_SCENE
from lookpress.web_media.on_model_backgrounds import (
    BACKGROUNDS,
    CUSTOM_BACKGROUND,
    DEFAULT_BACKGROUND,
    get_background,
    on_model_scene,
)


def test_studio_white_is_the_default_and_the_editor_default() -> None:
    assert BACKGROUNDS[0].id == DEFAULT_BACKGROUND == "studio_white"
    assert BACKGROUNDS[0].label == "Studio white"
    assert get_background(DEFAULT_BACKGROUND).instruction == ON_MODEL_DEFAULT_SCENE


def test_the_catalog_offers_curated_presets_with_english_labels() -> None:
    labels = {b.id: b.label for b in BACKGROUNDS}

    assert labels == {
        "studio_white": "Studio white",
        "studio_grey": "Studio grey",
        "studio_cream": "Studio cream",
        "concrete": "Concrete wall",
        "brick": "Brick wall",
        "cafe": "Warm cafe interior",
        "street": "Blurred urban street",
        "custom": "Custom",
    }


def test_busy_presets_forbid_signs_and_writing() -> None:
    for preset in ("cafe", "street"):
        assert "no signs" in get_background(preset).instruction


def test_street_is_shallow_depth_of_field() -> None:
    assert "bokeh" in get_background("street").instruction


def test_only_the_custom_preset_uses_the_free_text_scene() -> None:
    assert on_model_scene(CUSTOM_BACKGROUND, " rooftop at dusk ") == "rooftop at dusk"
    assert on_model_scene(CUSTOM_BACKGROUND, "  ") == ""  # empty: the editor default (studio white)
    assert on_model_scene("cafe", "rooftop at dusk") == get_background("cafe").instruction


def test_unknown_background_raises() -> None:
    with pytest.raises(KeyError, match="background"):
        get_background("beach")
