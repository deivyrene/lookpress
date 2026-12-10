import pytest

from lookpress.core.domain import BrandKit
from lookpress.web_media.marketing_presets import MARKETING_PRESETS, get_preset

BRAND = BrandKit(name="Acme Apparel", colors=["#30261C", "#8C694D", "#FBFBFB"], tone="playful")


def test_the_four_marketing_presets_exist() -> None:
    assert set(MARKETING_PRESETS) == {"editorial_warm", "catalog_studio", "ugc_phone", "flash_editorial"}


@pytest.mark.parametrize("preset_id", sorted(MARKETING_PRESETS))
def test_every_preset_renders_with_its_defaults_and_guards_the_print(preset_id: str) -> None:
    preset = get_preset(preset_id)

    prompt = preset.instruction({}, image_count=1, brand_kit=BRAND)

    assert "{" not in prompt
    assert "image 1" in prompt
    assert "print" in prompt.lower()
    assert "#30261C" in prompt  # brand palette for the set and props
    assert "never write them" in prompt  # a model once painted the hex codes on swatch cards
    assert "duplicate" in prompt.lower()  # one take, no cloned people
    assert "logo" in prompt.lower()  # no invented or third-party branding
    assert preset.aspect_ratio in {"16:9", "4:5", "3:2", "2:3", "1:1", "4:3", "3:4", "5:4", "9:16", "21:9"}


def test_values_override_defaults() -> None:
    prompt = get_preset("catalog_studio").instruction({"backdrop": "sage green"}, image_count=1)

    assert "sage green" in prompt


def test_unknown_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"unknown parameter.*scnee"):
        get_preset("editorial_warm").instruction({"scnee": "a bar"}, image_count=1)


def test_several_input_photos_are_described_as_references() -> None:
    preset = get_preset("editorial_warm")

    single = preset.instruction({}, image_count=1)
    multi = preset.instruction({}, image_count=3)

    assert "images 2 to 3" in multi
    assert "images 2" not in single


def test_image_count_is_bounded() -> None:
    preset = get_preset("ugc_phone")

    with pytest.raises(ValueError, match="at least one"):
        preset.instruction({}, image_count=0)
    with pytest.raises(ValueError, match="at most"):
        preset.instruction({}, image_count=preset.max_images + 1)


def test_unknown_preset() -> None:
    with pytest.raises(KeyError, match="unknown preset"):
        get_preset("polaroid")
