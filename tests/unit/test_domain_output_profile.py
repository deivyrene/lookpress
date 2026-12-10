from pathlib import Path

import pytest
from pydantic import ValidationError

from lookpress.core.domain import ImageFormat, OutputProfile, Transparency
from lookpress.infrastructure.profile_loader import (
    DEFAULT_PROFILE_DIRS,
    load_profile,
    load_profile_registry,
)

DTF_YAML = """
id: dtf
name: DTF transfer
module: printing
dpi: 300
format: png
color_mode: RGBA
transparency: required
aspect_ratio: "1:1"
min_long_side_px: 4500
prompt_rules:
  - no soft shadows
  - no gradients
prompt_suffix: solid plain white background
post_process: [remove_background, harden_alpha, upscale, validate]
mockup: tshirt
"""


def _profile(**overrides: object) -> OutputProfile:
    base: dict[str, object] = {
        "id": "x",
        "name": "X",
        "module": "printing",
        "dpi": 300,
        "format": "png",
        "transparency": "required",
    }
    return OutputProfile.model_validate(base | overrides)


def test_load_profile_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "dtf.yaml"
    path.write_text(DTF_YAML)

    profile = load_profile(path)

    assert profile.id == "dtf"
    assert profile.format is ImageFormat.PNG
    assert profile.transparency is Transparency.REQUIRED
    assert profile.min_long_side_px == 4500
    assert profile.prompt_rules == ["no soft shadows", "no gradients"]
    assert profile.post_process == ["remove_background", "harden_alpha", "upscale", "validate"]
    assert profile.mockup == "tshirt"


def test_aspect_ratio_must_look_like_w_colon_h() -> None:
    with pytest.raises(ValidationError):
        _profile(aspect_ratio="square")


def test_required_transparency_rejects_jpeg() -> None:
    with pytest.raises(ValidationError):
        _profile(format="jpeg", transparency="required")


def test_forbidden_transparency_rejects_rgba_color_mode() -> None:
    with pytest.raises(ValidationError):
        _profile(transparency="forbidden", color_mode="RGBA")


def test_dpi_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        _profile(dpi=0)


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _profile(colour="red")


def test_size_defines_aspect_ratio_and_long_side() -> None:
    profile = _profile(
        width_px=1080, height_px=1350, format="jpeg", transparency="forbidden", color_mode="RGB"
    )

    assert profile.long_side_px == 1350


def test_registry_loads_shipped_print_profiles() -> None:
    registry = load_profile_registry(DEFAULT_PROFILE_DIRS)

    assert {"dtf", "sublimation", "screen_print"} <= set(registry.ids())
    dtf = registry.get("dtf")
    assert dtf.format is ImageFormat.PNG
    assert dtf.color_mode == "RGBA"
    assert dtf.dpi == 300
    assert dtf.min_long_side_px is not None
    assert dtf.min_long_side_px >= 4500
    assert dtf.transparency is Transparency.REQUIRED
    assert "harden_alpha" in dtf.post_process
    rules = " ".join(dtf.prompt_rules).lower()
    assert "shadow" in rules
    assert "gradient" in rules
    assert "solid plain" in dtf.prompt_suffix.lower()
    assert registry.get("sublimation").transparency is Transparency.FORBIDDEN


def test_registry_filters_by_module_and_rejects_unknown_ids() -> None:
    registry = load_profile_registry(DEFAULT_PROFILE_DIRS)

    assert all(p.module == "printing" for p in registry.by_module("printing"))
    with pytest.raises(KeyError):
        registry.get("nope")


def test_registry_rejects_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(DTF_YAML)
    (tmp_path / "b.yaml").write_text(DTF_YAML)

    with pytest.raises(ValueError, match="dtf"):
        load_profile_registry([tmp_path])


def test_registry_ignores_missing_dirs(tmp_path: Path) -> None:
    registry = load_profile_registry([tmp_path / "missing"])

    assert registry.ids() == []
