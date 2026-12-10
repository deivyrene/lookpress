"""Ports: what the application needs from the outside world. Adapters live in `infrastructure`."""

from collections.abc import Sequence
from datetime import date
from typing import Protocol, runtime_checkable

from lookpress.core.domain import Design
from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ModelInfo


@runtime_checkable
class ImageGenerator(Protocol):
    """Text-to-image. Raises `ProviderError` on failure."""

    provider: str

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]: ...

    async def list_models(self) -> list[ModelInfo]: ...

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        """Expected USD for `n` images, or None when the price is unknown."""
        ...


@runtime_checkable
class ImageEditor(Protocol):
    """Image + instruction -> new image (lifestyle scenes, background replacement...)."""

    provider: str

    async def edit(
        self,
        image: bytes,
        instruction: str,
        *,
        model_id: str | None = None,
        media_type: str = "image/png",
        aspect_ratio: str | None = None,  # e.g. "4:3"; None keeps the provider's default
    ) -> GeneratedImage: ...


@runtime_checkable
class ReferenceImageEditor(Protocol):
    """Several input photos + instruction -> one new image (e.g. Nano Banana Pro edit)."""

    provider: str
    default_model: str  # used when a request names no model (cost estimate, budget guard)

    async def edit_references(
        self,
        images: Sequence[tuple[bytes, str]],  # (data, media type); image 1 first
        instruction: str,
        *,
        model_id: str | None = None,
        aspect_ratio: str | None = None,  # None keeps the first photo's ratio
        resolution: str | None = None,  # provider-specific, e.g. "2K"
    ) -> GeneratedImage: ...

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None: ...


@runtime_checkable
class BackgroundRemover(Protocol):
    provider: str

    async def remove_background(self, image: bytes) -> GeneratedImage: ...


@runtime_checkable
class Upscaler(Protocol):
    provider: str

    async def upscale(self, image: bytes, *, prompt: str | None = None) -> GeneratedImage: ...


@runtime_checkable
class AssetStorage(Protocol):
    def save(self, data: bytes, *, name: str, media_type: str) -> str:
        """Persist bytes and return an opaque reference (path, key, URL)."""
        ...

    def load(self, ref: str) -> bytes: ...


@runtime_checkable
class GenerationRepository(Protocol):
    def save(self, design: Design) -> None: ...

    def get(self, design_id: str) -> Design | None: ...

    def list_recent(self, limit: int = 50) -> list[Design]: ...

    def set_favorite(self, variant_id: str, favorite: bool) -> None: ...


@runtime_checkable
class CostLedger(Protocol):
    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None: ...

    def spent_on(self, day: date) -> float: ...

    def remaining_today(self) -> float:
        """Daily budget minus today's spend (may be negative)."""
        ...
