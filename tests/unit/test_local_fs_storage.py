from pathlib import Path

import pytest

from lookpress.core.ports import AssetStorage
from lookpress.infrastructure.storage.local_fs import LocalFsStorage


def test_implements_asset_storage_port(tmp_path: Path) -> None:
    assert isinstance(LocalFsStorage(tmp_path), AssetStorage)


def test_round_trips_bytes_under_the_data_dir(tmp_path: Path) -> None:
    storage = LocalFsStorage(tmp_path / "data")

    ref = storage.save(b"png-bytes", name="fox design", media_type="image/png")

    path = Path(ref)
    assert path.is_file()
    assert path.is_relative_to((tmp_path / "data").resolve())
    assert path.suffix == ".png"
    assert storage.load(ref) == b"png-bytes"


def test_same_name_never_overwrites(tmp_path: Path) -> None:
    storage = LocalFsStorage(tmp_path)

    first = storage.save(b"a", name="x", media_type="image/png")
    second = storage.save(b"b", name="x", media_type="image/png")

    assert first != second
    assert storage.load(first) == b"a"


def test_extension_follows_media_type(tmp_path: Path) -> None:
    storage = LocalFsStorage(tmp_path)

    assert storage.save(b"x", name="photo", media_type="image/jpeg").endswith(".jpg")
    assert storage.save(b"x", name="photo", media_type="image/webp").endswith(".webp")


def test_unsafe_names_are_sanitized(tmp_path: Path) -> None:
    storage = LocalFsStorage(tmp_path / "data")

    ref = storage.save(b"x", name="../../etc/passwd", media_type="image/png")

    assert Path(ref).is_relative_to((tmp_path / "data").resolve())


def test_load_refuses_paths_outside_the_data_dir(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"nope")
    storage = LocalFsStorage(tmp_path / "data")

    with pytest.raises(ValueError):
        storage.load(str(outside))


def test_accented_names_are_transliterated_like_the_ui_exports(tmp_path) -> None:
    from lookpress.core.slug import slugify

    storage = LocalFsStorage(tmp_path)

    ref = storage.save(b"x", name="Polera café ñandú", media_type="image/png")

    assert ref.endswith("-Polera-cafe-nandu.png")
    assert slugify("¡¡!!", default="producto") == "producto"
