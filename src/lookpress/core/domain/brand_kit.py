"""Brand kit: identity injected into prompts and compositions."""

import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

_HEX_COLOR = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


@dataclass(frozen=True)
class BrandColors:
    primary: str
    accent: str
    light: str


class BrandKit(BaseModel):
    """`colors` are ordered by role: primary (text), accent (highlights), light (panels).
    `fonts` are font file names: display (headlines) first, then body (price, CTA)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    colors: list[str] = Field(default_factory=list)
    logo_path: Path | None = None
    fonts: list[str] = Field(default_factory=list)
    tone: str | None = None

    @field_validator("colors")
    @classmethod
    def _hex_colors(cls, colors: list[str]) -> list[str]:
        for color in colors:
            if not _HEX_COLOR.match(color):
                raise ValueError(f"invalid hex color: {color!r}")
        return colors

    def prompt_fragment(self) -> str:
        """Prompt text for the parts of the brand a model can render (fonts/logo are composed locally)."""
        parts = []
        if self.colors:
            parts.append(f"brand color palette {', '.join(self.colors)}")
        if self.tone:
            parts.append(f"{self.tone} tone")
        return ", ".join(parts)

    @property
    def extra_colors(self) -> list[str]:
        """Palette colors beyond the three roles: they reach prompts but have no layout role."""
        return self.colors[3:]

    def roles(self) -> BrandColors:
        primary = self.colors[0] if self.colors else "#222222"
        accent = self.colors[1] if len(self.colors) > 1 else primary
        light = self.colors[2] if len(self.colors) > 2 else "#FFFFFF"
        return BrandColors(primary=primary, accent=accent, light=light)
