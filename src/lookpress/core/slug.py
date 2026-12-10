"""File-name slugs shared by storage and exports."""

import re
import unicodedata

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
MAX_SLUG_LENGTH = 60


def slugify(name: str, *, default: str) -> str:
    """ASCII slug of `name` (accents transliterated, other characters as '-'), or `default`."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return _UNSAFE.sub("-", ascii_name).strip("-")[:MAX_SLUG_LENGTH] or default
