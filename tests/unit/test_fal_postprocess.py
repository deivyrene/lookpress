"""Unit tests for fal.ai post-processing adapters (BiRefNet v2 + Real-ESRGAN)."""

import io

import httpx
import pytest
import respx
from PIL import Image

from lookpress.config import load_price_table
from lookpress.infrastructure.providers.fal import (
    BIREFNET_MODEL,
    ESRGAN_MODEL,
    FAL_BASE_URL,
    FalPostProcessor,
)


def _png_bytes(size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, (10, 20, 30, 255)).save(buf, format="PNG")
    return buf.getvalue()


@respx.mock
@pytest.mark.asyncio
async def test_fal_remove_background_calls_birefnet_and_downloads_image() -> None:
    output = _png_bytes((32, 32))
    respx.post(f"{FAL_BASE_URL}/{BIREFNET_MODEL}").mock(
        return_value=httpx.Response(200, json={"image": {"url": "https://cdn.fal.ai/cutout.png"}})
    )
    respx.get("https://cdn.fal.ai/cutout.png").mock(return_value=httpx.Response(200, content=output))

    async with httpx.AsyncClient() as client:
        adapter = FalPostProcessor("test-key", client=client, prices=load_price_table())
        result = await adapter.remove_background(_png_bytes())

    assert result.data == output
    assert result.provider == "fal"
    assert result.model_id == BIREFNET_MODEL
    assert result.cost_usd == adapter.estimate_remove_background_cost() == 0.01


@respx.mock
@pytest.mark.asyncio
async def test_fal_upscale_calls_esrgan_and_downloads_image() -> None:
    output = _png_bytes((128, 128))
    respx.post(f"{FAL_BASE_URL}/{ESRGAN_MODEL}").mock(
        return_value=httpx.Response(200, json={"image": {"url": "https://cdn.fal.ai/up.png"}})
    )
    respx.get("https://cdn.fal.ai/up.png").mock(return_value=httpx.Response(200, content=output))

    async with httpx.AsyncClient() as client:
        adapter = FalPostProcessor("test-key", client=client, prices=load_price_table())
        result = await adapter.upscale(_png_bytes())

    assert result.data == output
    assert result.provider == "fal"
    assert result.model_id == ESRGAN_MODEL
    assert result.cost_usd == adapter.estimate_upscale_cost(32, 32) == 0.02
