"""Editable brand kit persisted as a user copy under the data dir.

The bundled YAML (or `BRAND_KIT_PATH`) is the read-only default; edits made in the UI are saved
to `<data_dir>/brand_kit/brand_kit.yaml`, next to the uploaded logo, so the repository's assets
never change at runtime. Once that copy exists it wins over the default.
"""

import io
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

from lookpress.core.domain import BrandKit
from lookpress.infrastructure.brand_kit_loader import load_brand_kit

USER_DIR = "brand_kit"
USER_FILE = "brand_kit.yaml"
LOGO_FILE = "logo.png"


class BrandKitStore:
    def __init__(self, data_dir: Path, *, default_path: Path) -> None:
        self._dir = data_dir.resolve() / USER_DIR
        self._default_path = default_path
        self._current: BrandKit | None = None

    @property
    def path(self) -> Path:
        """Where the user copy is (or will be) written."""
        return self._dir / USER_FILE

    @property
    def source(self) -> Path:
        """The file the active kit comes from."""
        return self.path if self.path.is_file() else self._default_path

    @property
    def current(self) -> BrandKit:
        if self._current is None:
            self._current = load_brand_kit(self.source)
        return self._current

    def save(self, kit: BrandKit) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        data = kit.model_dump(mode="json", exclude_none=False)
        if kit.logo_path is not None:
            logo = Path(kit.logo_path).resolve()
            data["logo_path"] = str(logo.relative_to(self._dir) if logo.is_relative_to(self._dir) else logo)
        self.path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        self._current = kit
        return self.path

    def save_logo(self, image: bytes) -> Path:
        """Store an uploaded logo as PNG (transparency kept) and return its path."""
        try:
            with Image.open(io.BytesIO(image)) as logo:
                rgba = logo.convert("RGBA")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("the logo must be an image file (PNG, JPEG or WebP)") from exc
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / LOGO_FILE
        rgba.save(path, format="PNG")
        return path
