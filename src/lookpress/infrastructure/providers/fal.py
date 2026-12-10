"""fal.ai adapters (synchronous `fal.run` endpoint). Report no cost; prices come from the table.

Shape verified in spikes/provider_spike.py: `POST https://fal.run/{model}` with
`Authorization: Key ...` returns `images[].url`, which are then downloaded. The Nano Banana Pro
edit endpoint takes its input photos inline as data URIs in `image_urls` (no upload step).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ModelInfo
from lookpress.infrastructure.providers._base import HttpAdapter
from lookpress.infrastructure.providers._http import (
    Stopwatch,
    malformed,
    send,
    sniff_media_type,
    to_data_url,
)

FAL_BASE_URL = "https://fal.run"
PROVIDER = "fal"
MODELS = ("fal-ai/z-image/turbo",)
LONG_SIDE_PX = 2048
NANO_BANANA_PRO_EDIT = "fal-ai/nano-banana-pro/edit"
BIREFNET_MODEL = "fal-ai/birefnet/v2"
ESRGAN_MODEL = "fal-ai/esrgan"
DEFAULT_EDIT_RESOLUTION = "2K"


def image_size(aspect_ratio: str | None, long_side: int = LONG_SIDE_PX) -> dict[str, int]:
    if not aspect_ratio:
        return {"width": long_side, "height": long_side}
    w, h = (int(part) for part in aspect_ratio.split(":"))
    if w >= h:
        return {"width": long_side, "height": long_side * h // w}
    return {"width": long_side * w // h, "height": long_side}


class _FalClient(HttpAdapter):
    provider = PROVIDER
    key_field = "fal_key"
    key_env = "FAL_KEY"

    async def _run(self, model: str, payload: Mapping[str, Any]) -> list[GeneratedImage]:
        """POST `payload` to `model`, download every returned image and price it from the table."""
        watch = Stopwatch()
        response = await send(
            self._client,
            "POST",
            f"{FAL_BASE_URL}/{model}",
            provider=PROVIDER,
            model_id=model,
            headers={"Authorization": f"Key {self._api_key}"},
            json=payload,
        )
        try:
            body = response.json()
            if "images" in body:
                urls = [image["url"] for image in body["images"]]
            elif "image" in body and isinstance(body["image"], Mapping):
                urls = [body["image"]["url"]]
            else:
                raise KeyError("images")
        except (ValueError, KeyError, TypeError) as exc:
            raise malformed(PROVIDER, model, type(exc).__name__) from None
        if not urls:
            raise malformed(PROVIDER, model, "no images returned")

        datas = [
            (await send(self._client, "GET", url, provider=PROVIDER, model_id=model)).content for url in urls
        ]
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


class FalImageGenerator(_FalClient):
    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        return await self._run(
            request.model_id,
            {
                "prompt": request.prompt,
                "image_size": image_size(request.aspect_ratio),
                "num_images": request.n,
                "output_format": "png",
                **request.params,
            },
        )

    async def list_models(self) -> list[ModelInfo]:
        return [self._model_info(model_id) for model_id in MODELS]


class FalImageEditor(_FalClient):
    """Nano Banana Pro edits: one or more real photos + an instruction -> one image."""

    default_model = NANO_BANANA_PRO_EDIT

    async def edit(
        self,
        image: bytes,
        instruction: str,
        *,
        model_id: str | None = None,
        media_type: str = "image/png",
        aspect_ratio: str | None = None,
    ) -> GeneratedImage:
        return await self.edit_references(
            [(image, media_type)], instruction, model_id=model_id, aspect_ratio=aspect_ratio
        )

    async def edit_references(
        self,
        images: Sequence[tuple[bytes, str]],
        instruction: str,
        *,
        model_id: str | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
    ) -> GeneratedImage:
        if not images:
            raise ValueError("an edit needs at least one input photo")
        model = model_id or NANO_BANANA_PRO_EDIT
        payload = {
            "prompt": instruction,
            "image_urls": [to_data_url(data, media_type) for data, media_type in images],
            "num_images": 1,
            "aspect_ratio": aspect_ratio or "auto",
            "resolution": resolution or DEFAULT_EDIT_RESOLUTION,
            "output_format": "png",
        }
        [result, *_] = await self._run(model, payload)
        return result


class FalPostProcessor(_FalClient):
    """Implements BackgroundRemover (BiRefNet v2) and Upscaler (Real-ESRGAN) via fal.ai."""

    async def remove_background(self, image: bytes) -> GeneratedImage:
        media_type = sniff_media_type(image, "image/png")
        payload = {
            "image_url": to_data_url(image, media_type),
            "output_format": "png",
        }
        [result, *_] = await self._run(BIREFNET_MODEL, payload)
        return result

    async def upscale(self, image: bytes, *, prompt: str | None = None) -> GeneratedImage:
        del prompt  # ESRGAN is deterministic and does not take a prompt
        media_type = sniff_media_type(image, "image/png")
        payload = {
            "image_url": to_data_url(image, media_type),
            "scale": 4,
            "output_format": "png",
        }
        [result, *_] = await self._run(ESRGAN_MODEL, payload)
        return result

    def estimate_remove_background_cost(self) -> float | None:
        return self._prices.price(PROVIDER, BIREFNET_MODEL)

    def estimate_upscale_cost(self, width: int, height: int) -> float | None:
        del width, height
        return self._prices.price(PROVIDER, ESRGAN_MODEL)
