"""Designs and their variants (one generated image per variant)."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _new_id() -> str:
    return uuid4().hex


class Variant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(default_factory=_new_id)
    model_id: str
    provider: str
    image_bytes: bytes | None = Field(default=None, repr=False)
    image_path: Path | None = None
    media_type: str = "image/png"
    cost_usd: float | None = None
    latency_s: float
    favorite: bool = False

    @model_validator(mode="after")
    def _has_image(self) -> Self:
        if self.image_bytes is None and self.image_path is None:
            raise ValueError("variant needs image_bytes or image_path")
        return self

    def toggle_favorite(self) -> "Variant":
        return self.model_copy(update={"favorite": not self.favorite})


class Design(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=_new_id)
    prompt: str
    profile_id: str | None = None
    template_id: str | None = None
    variants: list[Variant] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def total_cost_usd(self) -> float:
        return sum(v.cost_usd for v in self.variants if v.cost_usd is not None)

    @property
    def favorites(self) -> list[Variant]:
        return [v for v in self.variants if v.favorite]
