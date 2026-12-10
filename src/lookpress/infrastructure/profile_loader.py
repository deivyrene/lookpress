"""Loads `OutputProfile`s from YAML files on disk."""

from collections.abc import Iterable
from pathlib import Path

import yaml

from lookpress.core.domain import OutputProfile, ProfileRegistry

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_DIRS: tuple[Path, ...] = (
    _PACKAGE_ROOT / "printing" / "profiles",
    _PACKAGE_ROOT / "web_media" / "profiles",
)


def load_profile(path: Path) -> OutputProfile:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return OutputProfile.model_validate(data)
    except ValueError as exc:
        raise ValueError(f"invalid output profile {path}: {exc}") from exc


def load_profile_registry(dirs: Iterable[Path] = DEFAULT_PROFILE_DIRS) -> ProfileRegistry:
    paths = [p for d in dirs if d.is_dir() for p in sorted(d.glob("*.yaml"))]
    return ProfileRegistry(load_profile(p) for p in paths)
