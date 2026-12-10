"""Builds provider adapters for every provider with a configured key."""

import httpx

from lookpress.config import Settings
from lookpress.core.ports import ImageEditor, ImageGenerator
from lookpress.infrastructure.providers.fal import FalImageGenerator
from lookpress.infrastructure.providers.openrouter import OpenRouterImageEditor, OpenRouterImageGenerator
from lookpress.infrastructure.providers.stability import StabilityAdapter
from lookpress.infrastructure.providers.xai import XaiImageGenerator

_GENERATORS = {
    "openrouter": OpenRouterImageGenerator,
    "stability": StabilityAdapter,
    "xai": XaiImageGenerator,
    "fal": FalImageGenerator,
}


def build_image_generators(
    settings: Settings, client: httpx.AsyncClient | None = None
) -> dict[str, ImageGenerator]:
    """Provider name -> generator, only for providers whose key is configured."""
    configured = settings.configured_providers()
    return {
        name: cls.from_settings(settings, client=client)
        for name, cls in _GENERATORS.items()
        if name in configured
    }


# Stability's edit endpoints (replace-background-and-relight, outpaint) are not wired yet:
# the spike only validated OpenRouter editing. fal's Nano Banana Pro editor serves the marketing
# CLI only (`app_factory.build_marketing`); offering it in the UI is a separate decision.
_EDITORS = {
    "openrouter": OpenRouterImageEditor,
}


def build_image_editors(
    settings: Settings, client: httpx.AsyncClient | None = None
) -> dict[str, ImageEditor]:
    """Provider name -> photo editor, only for providers whose key is configured."""
    configured = settings.configured_providers()
    return {
        name: cls.from_settings(settings, client=client)
        for name, cls in _EDITORS.items()
        if name in configured
    }
