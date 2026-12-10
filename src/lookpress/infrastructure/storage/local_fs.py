"""AssetStorage on the local filesystem. References are absolute paths inside the data dir."""

import mimetypes
from pathlib import Path
from uuid import uuid4

from lookpress.core.slug import slugify

_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


class LocalFsStorage:
    def __init__(self, root: Path = Path("data"), *, subdir: str = "assets") -> None:
        self._root = root.resolve()
        self._dir = self._root / subdir

    @property
    def root(self) -> Path:
        return self._root

    def save(self, data: bytes, *, name: str, media_type: str) -> str:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"{uuid4().hex[:12]}-{slugify(name, default='asset')}{_extension(media_type)}"
        path.write_bytes(data)
        return str(path)

    def load(self, ref: str) -> bytes:
        return self.path(ref).read_bytes()

    def path(self, ref: str) -> Path:
        """Resolve a reference to a file path, refusing anything outside the data dir."""
        path = Path(ref).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError(f"asset reference outside the data dir: {ref}")
        return path


def _extension(media_type: str) -> str:
    return _EXTENSIONS.get(media_type) or mimetypes.guess_extension(media_type) or ".bin"
