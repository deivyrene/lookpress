import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from lookpress.config import PriceTable, Settings
from lookpress.core.domain.generation import GenerationRequest, ProviderError
from lookpress.core.ports import ImageGenerator
from lookpress.infrastructure.providers.factory import build_image_generators
from lookpress.infrastructure.providers.fal import FAL_BASE_URL, FalImageGenerator
from lookpress.infrastructure.providers.xai import XAI_BASE_URL, XaiImageGenerator

PRICES = PriceTable(prices={"xai": {"grok-imagine-image-2.0": 0.02}, "fal": {"fal-ai/z-image/turbo": 0.01}})


@pytest.fixture
async def client():
    async with httpx.AsyncClient() as c:
        yield c


def test_adapters_satisfy_generator_port(client: httpx.AsyncClient) -> None:
    assert isinstance(XaiImageGenerator(api_key="k", prices=PRICES, client=client), ImageGenerator)
    assert isinstance(FalImageGenerator(api_key="k", prices=PRICES, client=client), ImageGenerator)


@respx.mock
async def test_xai_generate_uses_b64_and_price_table(
    client: httpx.AsyncClient, png: bytes, png_b64: str
) -> None:
    route = respx.post(f"{XAI_BASE_URL}/images/generations").respond(
        json={"data": [{"b64_json": png_b64}, {"b64_json": png_b64}]}
    )
    generator = XaiImageGenerator(api_key="xai-secret", prices=PRICES, client=client)

    images = await generator.generate(
        GenerationRequest(prompt="a fox", model_id="grok-imagine-image-2.0", n=2)
    )

    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer xai-secret"
    body = json.loads(sent.content)
    assert body == {
        "model": "grok-imagine-image-2.0",
        "prompt": "a fox",
        "n": 2,
        "response_format": "b64_json",
    }
    assert [i.data for i in images] == [png, png]
    assert all(i.cost_usd == pytest.approx(0.02) for i in images)
    assert images[0].provider == "xai"


@respx.mock
async def test_xai_falls_back_to_image_url(client: httpx.AsyncClient, png: bytes) -> None:
    respx.post(f"{XAI_BASE_URL}/images/generations").respond(
        json={"data": [{"url": "https://cdn.x.ai/img.png"}]}
    )
    respx.get("https://cdn.x.ai/img.png").respond(content=png)
    generator = XaiImageGenerator(api_key="k", prices=PRICES, client=client)

    [image] = await generator.generate(GenerationRequest(prompt="p", model_id="grok-imagine-image-2.0"))

    assert image.data == png
    assert image.media_type == "image/png"


@respx.mock
async def test_xai_rate_limit_is_retryable(client: httpx.AsyncClient) -> None:
    respx.post(f"{XAI_BASE_URL}/images/generations").respond(429)
    generator = XaiImageGenerator(api_key="k", prices=PRICES, client=client)

    with pytest.raises(ProviderError) as info:
        await generator.generate(GenerationRequest(prompt="p", model_id="grok-imagine-image-2.0"))

    assert info.value.retryable is True


@respx.mock
async def test_fal_generate_downloads_result_urls(client: httpx.AsyncClient, png: bytes) -> None:
    route = respx.post(f"{FAL_BASE_URL}/fal-ai/z-image/turbo").respond(
        json={"images": [{"url": "https://v3.fal.media/a.png"}], "seed": 1}
    )
    respx.get("https://v3.fal.media/a.png").respond(content=png)
    generator = FalImageGenerator(api_key="fal-secret", prices=PRICES, client=client)

    [image] = await generator.generate(
        GenerationRequest(prompt="a fox", model_id="fal-ai/z-image/turbo", aspect_ratio="1:1")
    )

    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Key fal-secret"
    body = json.loads(sent.content)
    assert body["prompt"] == "a fox"
    assert body["num_images"] == 1
    assert body["output_format"] == "png"
    assert body["image_size"] == {"width": 2048, "height": 2048}
    assert image.data == png
    assert image.cost_usd == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("ratio", "size"),
    [("16:9", {"width": 2048, "height": 1152}), ("4:5", {"width": 1638, "height": 2048})],
)
@respx.mock
async def test_fal_maps_aspect_ratio_to_image_size(
    client: httpx.AsyncClient, png: bytes, ratio: str, size: dict[str, int]
) -> None:
    route = respx.post(f"{FAL_BASE_URL}/fal-ai/z-image/turbo").respond(
        json={"images": [{"url": "https://v3.fal.media/a.png"}]}
    )
    respx.get("https://v3.fal.media/a.png").respond(content=png)
    generator = FalImageGenerator(api_key="k", prices=PRICES, client=client)

    await generator.generate(
        GenerationRequest(prompt="p", model_id="fal-ai/z-image/turbo", aspect_ratio=ratio)
    )

    assert json.loads(route.calls.last.request.content)["image_size"] == size


def test_factory_builds_only_configured_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=tmp_path / "x.env", xai_api_key=SecretStr("a"), fal_key=SecretStr("b"))

    generators = build_image_generators(settings)

    assert set(generators) == {"xai", "fal"}
    assert all(isinstance(g, ImageGenerator) for g in generators.values())
    assert all(name == g.provider for name, g in generators.items())
