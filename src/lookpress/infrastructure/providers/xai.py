"""xAI direct adapter (grok-imagine). Faster than via OpenRouter but reports no cost.

Shape verified in spikes/provider_spike.py: `POST /images/generations` with
`response_format: b64_json`; items may still come back as `url`.
"""

import base64

from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ModelInfo
from lookpress.infrastructure.providers._base import HttpAdapter
from lookpress.infrastructure.providers._http import Stopwatch, malformed, send, sniff_media_type

XAI_BASE_URL = "https://api.x.ai/v1"
PROVIDER = "xai"
MODELS = ("grok-imagine-image-2.0",)


class XaiImageGenerator(HttpAdapter):
    provider = PROVIDER
    key_field = "xai_api_key"
    key_env = "XAI_API_KEY"

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        model = request.model_id
        watch = Stopwatch()
        response = await send(
            self._client,
            "POST",
            f"{XAI_BASE_URL}/images/generations",
            provider=PROVIDER,
            model_id=model,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": model,
                "prompt": request.prompt,
                "n": request.n,
                "response_format": "b64_json",
                **request.params,
            },
        )
        try:
            items = response.json()["data"]
        except (ValueError, KeyError, TypeError) as exc:
            raise malformed(PROVIDER, model, type(exc).__name__) from None
        if not items:
            raise malformed(PROVIDER, model, "no images returned")

        datas = [await self._image_bytes(model, item) for item in items]
        latency = watch.elapsed()
        price = self._prices.price(PROVIDER, model)
        return [
            GeneratedImage(
                data=data,
                media_type=sniff_media_type(data, "image/png"),
                provider=PROVIDER,
                model_id=model,
                cost_usd=price,
                latency_s=latency,
            )
            for data in datas
        ]

    async def list_models(self) -> list[ModelInfo]:
        return [self._model_info(model_id) for model_id in MODELS]

    async def _image_bytes(self, model: str, item: dict) -> bytes:
        if "b64_json" in item:
            return base64.b64decode(item["b64_json"])
        if "url" in item:  # the API may ignore response_format
            return (await send(self._client, "GET", item["url"], provider=PROVIDER, model_id=model)).content
        raise malformed(PROVIDER, model, "image item has neither b64_json nor url")
