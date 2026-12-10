from pathlib import Path

import pytest
from pydantic import ValidationError

from lookpress.core.domain import BrandKit, OutputProfile, PromptTemplate

PROFILE = OutputProfile(
    id="dtf",
    name="DTF",
    module="printing",
    dpi=300,
    format="png",
    transparency="required",
    prompt_rules=["no soft shadows", "no gradients"],
    prompt_suffix="solid plain white background",
)


def test_template_lists_placeholders() -> None:
    template = PromptTemplate(id="t", name="T", template="T-shirt design about {subject} in {style} style")

    assert template.placeholders == {"subject", "style"}


def test_render_fills_placeholders_and_applies_defaults() -> None:
    template = PromptTemplate(
        id="t", name="T", template="{subject} in {style} style", defaults={"style": "retro"}
    )

    assert template.render({"subject": "coffee cup"}) == "coffee cup in retro style"


def test_render_raises_on_missing_placeholder() -> None:
    template = PromptTemplate(id="t", name="T", template="{subject} and {other}")

    with pytest.raises(ValueError, match="other"):
        template.render({"subject": "x"})


def test_render_combines_template_brand_kit_and_profile_rules_in_order() -> None:
    template = PromptTemplate(id="t", name="T", template="Print design of {subject}")
    brand = BrandKit(name="Acme", colors=["#FF0000", "#00ff00"], tone="playful")

    prompt = template.render({"subject": "a fox"}, profile=PROFILE, brand_kit=brand)

    assert prompt.startswith("Print design of a fox")
    assert "#FF0000" in prompt
    assert "playful" in prompt
    assert prompt.index("#FF0000") < prompt.index("no soft shadows") < prompt.index("no gradients")
    assert prompt.endswith("solid plain white background")


def test_brand_kit_validates_hex_colors() -> None:
    with pytest.raises(ValidationError):
        BrandKit(name="Acme", colors=["red"])


def test_brand_kit_without_colors_or_tone_adds_nothing() -> None:
    assert BrandKit(name="Acme", fonts=["Inter"], logo_path=Path("logo.png")).prompt_fragment() == ""
