"""Stability AI adapter: generation, background removal and upscaling.

Shapes verified in spikes/provider_spike.py: multipart POSTs under `/v2beta` with
`Accept: image/*` return raw image bytes. No cost is reported; prices come from the price table.
`upscale/fast` rejects inputs above 1 MP, so larger inputs use `upscale/conservative`.
The async `upscale/creative` endpoint is intentionally not supported yet.
"""

import asyncio
import io
from collections.abc import Mapping
from typing import Any

from PIL import Image, UnidentifiedImageError

from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ModelInfo, ProviderError
from lookpress.infrastructure.providers._base import HttpAdapter
from lookpress.infrastructure.providers._http import Stopwatch, send, sniff_media_type

STABILITY_BASE_URL = "https://api.stability.ai/v2beta"
PROVIDER = "stability"
FAST_UPSCALE_MAX_PIXELS = 1024 * 1024
DEFAULT_UPSCALE_PROMPT = "high quality print design, sharp clean edges, faithful details"

GENERATION_MODELS: dict[str, str] = {
    "stable-image-core": "/stable-image/generate/core",
    "stable-image-ultra": "/stable-image/generate/ultra",
}


class StabilityAdapter(HttpAdapter):
    """Implements ImageGenerator, BackgroundRemover and Upscaler."""

    provider = PROVIDER
    key_field = "stability_api_key"
    key_env = "STABILITY_API_KEY"

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        path = GENERATION_MODELS.get(request.model_id)
        if path is None:
            raise ProviderError(PROVIDER, request.model_id, "unsupported model", retryable=False)
        data: dict[str, Any] = {"prompt": request.prompt, "output_format": "png", **request.params}
        if request.aspect_ratio:
            data["aspect_ratio"] = request.aspect_ratio
        # The endpoint returns one image per call.
        return list(
            await asyncio.gather(*(self._call(path, request.model_id, data) for _ in range(request.n)))
        )

    async def list_models(self) -> list[ModelInfo]:
        return [self._model_info(model_id) for model_id in GENERATION_MODELS]

    async def remove_background(self, image: bytes) -> GeneratedImage:
        return await self._call(
            "/stable-image/edit/remove-background", "remove-background", {"output_format": "png"}, image
        )

    async def upscale(self, image: bytes, *, prompt: str | None = None) -> GeneratedImage:
        if _upscale_model(_pixel_count(image)) == "upscale-fast":
            return await self._call(
                "/stable-image/upscale/fast", "upscale-fast", {"output_format": "png"}, image
            )
        data = {"prompt": prompt or DEFAULT_UPSCALE_PROMPT, "output_format": "png"}
        return await self._call("/stable-image/upscale/conservative", "upscale-conservative", data, image)

    def estimate_remove_background_cost(self) -> float | None:
        return self._prices.price(PROVIDER, "remove-background")

    def estimate_upscale_cost(self, width: int, height: int) -> float | None:
        """Price of one `upscale` call on an input of `width x height`."""
        return self._prices.price(PROVIDER, _upscale_model(width * height))

    async def _call(
        self, path: str, model_id: str, data: Mapping[str, Any], image: bytes | None = None
    ) -> GeneratedImage:
        # The endpoints require multipart even without a file.
        files = {"image": ("image.png", image, "image/png")} if image is not None else {"none": ("", b"")}
        watch = Stopwatch()
        response = await send(
            self._client,
            "POST",
            f"{STABILITY_BASE_URL}{path}",
            provider=PROVIDER,
            model_id=model_id,
            headers={"Authorization": f"Bearer {self._api_key}", "Accept": "image/*"},
            data={k: str(v) for k, v in data.items()},
            files=files,
        )
        return GeneratedImage(
            data=response.content,
            media_type=sniff_media_type(response.content, "image/png"),
            provider=PROVIDER,
            model_id=model_id,
            cost_usd=self._prices.price(PROVIDER, model_id),
            latency_s=watch.elapsed(),
        )


def _upscale_model(pixels: int) -> str:
    return "upscale-fast" if pixels <= FAST_UPSCALE_MAX_PIXELS else "upscale-conservative"


def _pixel_count(image: bytes) -> int:
    try:
        with Image.open(io.BytesIO(image)) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError):
        raise ProviderError(PROVIDER, "upscale", "input is not a readable image", retryable=False) from None
    return width * height
