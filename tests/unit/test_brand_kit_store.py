"""The editable brand kit lives as a user copy under the data dir; the bundled YAML is the default."""

import io
from pathlib import Path

import pytest
from PIL import Image

from lookpress.core.domain import BrandKit
from lookpress.infrastructure.brand_kit_loader import DEFAULT_BRAND_KIT_PATH, load_brand_kit
from lookpress.infrastructure.brand_kit_store import BrandKitStore


def _logo_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (40, 20), (10, 20, 30, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_starts_from_the_bundled_kit_without_touching_it(tmp_path: Path) -> None:
    bundled = DEFAULT_BRAND_KIT_PATH.read_text(encoding="utf-8")
    store = BrandKitStore(tmp_path / "data", default_path=DEFAULT_BRAND_KIT_PATH)

    assert store.current.name == "Lookpress Studio"
    assert store.source == DEFAULT_BRAND_KIT_PATH
    store.save(store.current.model_copy(update={"tone": "serious"}))
    assert DEFAULT_BRAND_KIT_PATH.read_text(encoding="utf-8") == bundled


def test_save_writes_a_user_copy_that_wins_on_the_next_start(tmp_path: Path) -> None:
    data = tmp_path / "data"
    store = BrandKitStore(data, default_path=DEFAULT_BRAND_KIT_PATH)
    kit = BrandKit(name="Otra", colors=["#112233", "#445566", "#FFFFFF"], fonts=["Poppins-SemiBold.ttf"])

    path = store.save(kit)

    assert path == data / "brand_kit" / "brand_kit.yaml" and path.is_file()
    assert store.current == kit
    reopened = BrandKitStore(data, default_path=DEFAULT_BRAND_KIT_PATH)
    assert reopened.current == kit and reopened.source == path


def test_logo_is_stored_in_the_data_dir_and_kept_relative_in_the_yaml(tmp_path: Path) -> None:
    data = tmp_path / "data"
    store = BrandKitStore(data, default_path=DEFAULT_BRAND_KIT_PATH)

    logo = store.save_logo(_logo_png())
    store.save(store.current.model_copy(update={"logo_path": logo}))

    assert logo.parent == data.resolve() / "brand_kit" and logo.suffix == ".png"
    assert "logo_path: logo.png" in store.path.read_text(encoding="utf-8")
    assert load_brand_kit(store.path).logo_path == logo


def test_save_logo_rejects_files_that_are_not_images(tmp_path: Path) -> None:
    store = BrandKitStore(tmp_path / "data", default_path=DEFAULT_BRAND_KIT_PATH)

    with pytest.raises(ValueError, match="image"):
        store.save_logo(b"not an image")
