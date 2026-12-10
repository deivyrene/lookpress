from pathlib import Path

import gradio as gr
import pytest

from lookpress.config import Settings
from lookpress.ui.gradio_app import build_app


@pytest.fixture
def settings_factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for key in ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(key, raising=False)

    def make(**keys: str) -> Settings:
        for name, value in keys.items():
            monkeypatch.setenv(name, value)
        return Settings(_env_file=tmp_path / "missing.env", data_dir=tmp_path / "data")

    return make


def _rendered(app: gr.Blocks) -> str:
    return " ".join(str(getattr(block, "value", "")) for block in app.blocks.values())


def _labels(app: gr.Blocks) -> set[str]:
    return {str(getattr(block, "label", "")) for block in app.blocks.values()}


def test_app_builds_with_all_tabs(settings_factory) -> None:
    app = build_app(settings_factory(OPENROUTER_API_KEY="x"))

    assert isinstance(app, gr.Blocks)
    assert {"Print", "Gang Sheet", "Web & Social", "Brand Kit", "Gallery", "History"} <= _labels(app)
    assert "Active providers: **openrouter**" in _rendered(app)


def test_app_builds_without_keys_and_shows_a_notice(settings_factory) -> None:
    app = build_app(settings_factory())

    assert "No AI providers configured" in _rendered(app)


def test_web_tab_offers_formats_and_brand_tab_shows_the_active_kit(settings_factory) -> None:
    app = build_app(settings_factory())

    assert {
        "Real product photo",
        "Formats",
        "On-model photo (AI)",
        "Model description",
        "Generate set",
        "Brand name",
    } <= _labels(app) | {str(getattr(block, "value", "")) for block in app.blocks.values()}
    assert "Lookpress Studio" in _rendered(app)


def _block(app: gr.Blocks, label: str):
    [block] = [b for b in app.blocks.values() if getattr(b, "label", None) == label]
    return block


def test_on_model_fields_are_enabled_by_the_checkbox_and_drive_the_estimate(settings_factory) -> None:
    app = build_app(settings_factory())
    checkbox = _block(app, "On-model photo (AI)")
    description = _block(app, "Model description")
    scene = _block(app, "Custom background / scene for on-model photo (optional)")
    poses = _block(app, "Poses")

    assert description.interactive is False and scene.interactive is False and poses.interactive is False
    outputs_by_trigger: dict[tuple[int, str], set[int]] = {}
    for fn in app.fns.values():
        for target in fn.targets:
            outputs_by_trigger.setdefault(target, set()).update(o._id for o in fn.outputs)
    assert {description._id, scene._id, poses._id} <= outputs_by_trigger[(checkbox._id, "change")]
    [estimate] = outputs_by_trigger[(poses._id, "change")]  # only the pose count changes the cost
    for field in (description, scene):
        assert estimate not in outputs_by_trigger.get((field._id, "change"), set())


def test_background_and_grain_follow_the_on_model_checkbox(settings_factory) -> None:
    app = build_app(settings_factory())
    checkbox = _block(app, "On-model photo (AI)")
    background = _block(app, "Background")
    grain = _block(app, "Subtle film grain")
    scene = _block(app, "Custom background / scene for on-model photo (optional)")

    assert background.interactive is False and grain.interactive is False
    assert background.value == "studio_white" and grain.value is True
    outputs_by_trigger: dict[tuple[int, str], set[int]] = {}
    for fn in app.fns.values():
        for target in fn.targets:
            outputs_by_trigger.setdefault(target, set()).update(o._id for o in fn.outputs)
    assert {background._id, grain._id, scene._id} <= outputs_by_trigger[(checkbox._id, "change")]
    assert scene._id in outputs_by_trigger[(background._id, "change")]  # custom enables the scene box
    [estimate] = outputs_by_trigger[(_block(app, "Poses")._id, "change")]
    for field in (background, grain):  # free choices: they never change the estimate
        assert estimate not in outputs_by_trigger.get((field._id, "change"), set())
