"""Value objects exchanged between the application layer and image providers."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# Aspect ratios every generation provider accepts; profiles may need others (e.g. a 17:7 mug
# wrap), in which case the nearest one is requested and the print pipeline crops to size.
SUPPORTED_ASPECT_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")


def _ratio(value: str) -> float:
    width, height = (int(part) for part in value.split(":"))
    return width / height


def nearest_supported_aspect_ratio(aspect_ratio: str | None) -> str | None:
    """The supported ratio closest to `aspect_ratio` (compared on a log scale)."""
    if aspect_ratio is None:
        return None
    target = math.log(_ratio(aspect_ratio))
    return min(SUPPORTED_ASPECT_RATIOS, key=lambda r: abs(math.log(_ratio(r)) - target))


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    model_id: str
    n: int = 1
    aspect_ratio: str | None = "1:1"
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes = field(repr=False)
    media_type: str
    provider: str
    model_id: str
    cost_usd: float | None
    latency_s: float


@dataclass(frozen=True)
class ModelInfo:
    id: str
    provider: str
    name: str | None = None
    price_per_image_usd: float | None = None


class ProviderError(Exception):
    """A provider call failed. `retryable` marks transient failures (429, 5xx, timeouts)."""

    def __init__(
        self,
        provider: str,
        model_id: str,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(f"{provider}/{model_id}: {message}")
        self.provider = provider
        self.model_id = model_id
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
