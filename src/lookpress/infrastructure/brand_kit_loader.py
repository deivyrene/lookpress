"""Loads a `BrandKit` from YAML. A relative `logo_path` is resolved next to the YAML file."""

from pathlib import Path

import yaml

from lookpress.core.domain import BrandKit

DEFAULT_BRAND_KIT_PATH = Path(__file__).resolve().parents[1] / "assets" / "brand_kits" / "default.yaml"


def load_brand_kit(path: Path = DEFAULT_BRAND_KIT_PATH) -> BrandKit:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    logo = data.get("logo_path")
    if logo and not Path(logo).is_absolute():
        data["logo_path"] = path.parent / logo
    try:
        return BrandKit.model_validate(data)
    except ValueError as exc:
        raise ValueError(f"invalid brand kit {path}: {exc}") from exc
