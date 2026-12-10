"""OpenRouter adapter: text-to-image, image editing and the live image-model catalog.

Shapes verified in spikes/provider_spike.py: `POST /images` returns `data[].b64_json` plus
`usage.cost` (total USD for the request); `GET /images/models` lists the catalog.
"""

import asyncio
import base64
from collections.abc import Mapping
from typing import Any

import httpx

from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ModelInfo
from lookpress.infrastructure.providers._base import HttpAdapter
from lookpress.infrastructure.providers._http import (
    Stopwatch,
    malformed,
    send,
    sniff_media_type,
    to_data_url,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PROVIDER = "openrouter"
DEFAULT_EDIT_MODEL = "google/gemini-nano-banana-2.1"

# Curated defaults from the spike (model id -> extra request params). Also the catalog fallback.
STATIC_MODELS: dict[str, dict[str, Any]] = {
    "google/gemini-nano-banana-2.1": {"resolution": "2K"},
    "x-ai/grok-imagine-image-2.0": {"resolution": "2K", "quality": "medium"},
    "openai/gpt-image-2": {"quality": "high", "output_format": "png"},
    "black-forest-labs/flux-3-image": {"resolution": "2K"},
    "recraft/recraft-v4.1-pro-vector": {"output_format": "svg"},
    "bytedance-seed/seedream-5-5": {"resolution": "2K", "output_format": "png"},
    "qwen/qwen-image-3": {},
}


class _OpenRouterClient(HttpAdapter):
    provider = PROVIDER
    key_field = "openrouter_api_key"
    key_env = "OPENROUTER_API_KEY"

    async def _post_images(self, model_id: str, payload: Mapping[str, Any]) -> list[GeneratedImage]:
        watch = Stopwatch()
        response = await send(
            self._client,
            "POST",
            f"{OPENROUTER_BASE_URL}/images",
            provider=PROVIDER,
            model_id=model_id,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
        )
        latency = watch.elapsed()
        try:
            body = response.json()
            items = body["data"]
            datas = [base64.b64decode(item["b64_json"]) for item in items]
        except (ValueError, KeyError, TypeError) as exc:
            raise malformed(PROVIDER, model_id, type(exc).__name__) from None
        if not datas:
            raise malformed(PROVIDER, model_id, "no images returned")

        total_cost = (body.get("usage") or {}).get("cost")
        per_image = float(total_cost) / len(datas) if total_cost is not None else None
        return [
            GeneratedImage(
                data=data,
                media_type=item.get("media_type") or sniff_media_type(data, "image/png"),
                provider=PROVIDER,
                model_id=model_id,
                cost_usd=per_image,
                latency_s=latency,
            )
            for item, data in zip(items, datas, strict=True)
        ]


class OpenRouterImageGenerator(_OpenRouterClient):
    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        # Some models (e.g. Nano Banana via Google) reject n>1, so fan out n single-image calls.
        batches = await asyncio.gather(*(self._generate_one(request) for _ in range(request.n)))
        return [image for batch in batches for image in batch]

    async def _generate_one(self, request: GenerationRequest) -> list[GeneratedImage]:
        payload: dict[str, Any] = {
            "model": request.model_id,
            "prompt": request.prompt,
            "n": 1,
            **STATIC_MODELS.get(request.model_id, {}),
            **request.params,
        }
        if request.aspect_ratio:
            payload["aspect_ratio"] = request.aspect_ratio
        return await self._post_images(request.model_id, payload)

    async def list_models(self) -> list[ModelInfo]:
        """Live catalog; falls back to the curated static list if the call fails."""
        try:
            response = await self._client.get(f"{OPENROUTER_BASE_URL}/images/models")
            response.raise_for_status()
            payload = response.json()
            entries = payload.get("data", payload) if isinstance(payload, dict) else payload
            models = [self._model_info(e["id"], e.get("name")) for e in entries]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            models = []
        return models or [self._model_info(model_id) for model_id in STATIC_MODELS]


class OpenRouterImageEditor(_OpenRouterClient):
    """Image + instruction via `input_references` (Nano Banana by default)."""

    default_model = DEFAULT_EDIT_MODEL

    async def edit(
        self,
        image: bytes,
        instruction: str,
        *,
        model_id: str | None = None,
        media_type: str = "image/png",
        aspect_ratio: str | None = None,
    ) -> GeneratedImage:
        model = model_id or DEFAULT_EDIT_MODEL
        payload: dict[str, Any] = {
            "model": model,
            "prompt": instruction,
            "n": 1,
            **STATIC_MODELS.get(model, {}),
            "input_references": [{"type": "image_url", "image_url": {"url": to_data_url(image, media_type)}}],
        }
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        [result, *_] = await self._post_images(model, payload)
        return result
