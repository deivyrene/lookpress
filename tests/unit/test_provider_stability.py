from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from lookpress.config import PriceTable, Settings
from lookpress.core.domain.generation import GenerationRequest, ProviderError
from lookpress.core.ports import BackgroundRemover, ImageGenerator, Upscaler
from lookpress.infrastructure.providers.stability import STABILITY_BASE_URL, StabilityAdapter

KEY = "sk-stab-secret"
PRICES = PriceTable(
    prices={
        "stability": {
            "stable-image-core": 0.03,
            "remove-background": 0.05,
            "upscale-fast": 0.02,
            "upscale-conservative": 0.4,
        }
    }
)


@pytest.fixture
async def adapter():
    async with httpx.AsyncClient() as client:
        yield StabilityAdapter(api_key=KEY, prices=PRICES, client=client)


def test_adapter_satisfies_ports(adapter: StabilityAdapter) -> None:
    assert isinstance(adapter, ImageGenerator)
    assert isinstance(adapter, BackgroundRemover)
    assert isinstance(adapter, Upscaler)


@respx.mock
async def test_generate_core_posts_multipart_and_prices_from_table(
    adapter: StabilityAdapter, png: bytes
) -> None:
    route = respx.post(f"{STABILITY_BASE_URL}/stable-image/generate/core").respond(
        content=png, headers={"content-type": "image/png"}
    )

    images = await adapter.generate(
        GenerationRequest(prompt="a fox", model_id="stable-image-core", n=2, aspect_ratio="1:1")
    )

    assert route.call_count == 2
    sent = route.calls.last.request
    assert sent.headers["Authorization"] == f"Bearer {KEY}"
    assert sent.headers["Accept"] == "image/*"
    assert sent.headers["content-type"].startswith("multipart/form-data")
    assert b'name="prompt"' in sent.content
    assert b"a fox" in sent.content
    assert [i.data for i in images] == [png, png]
    assert all(i.cost_usd == pytest.approx(0.03) for i in images)
    assert images[0].media_type == "image/png"


async def test_generate_rejects_unknown_model(adapter: StabilityAdapter) -> None:
    with pytest.raises(ProviderError):
        await adapter.generate(GenerationRequest(prompt="p", model_id="sd-1.5"))


@respx.mock
async def test_remove_background_uploads_image(adapter: StabilityAdapter, png: bytes) -> None:
    route = respx.post(f"{STABILITY_BASE_URL}/stable-image/edit/remove-background").respond(content=png)

    result = await adapter.remove_background(png)

    assert b'name="image"' in route.calls.last.request.content
    assert result.cost_usd == pytest.approx(0.05)
    assert result.model_id == "remove-background"


@respx.mock
async def test_upscale_uses_fast_for_inputs_up_to_one_megapixel(adapter: StabilityAdapter, make_png) -> None:
    fast = respx.post(f"{STABILITY_BASE_URL}/stable-image/upscale/fast").respond(content=make_png(64, 64))

    result = await adapter.upscale(make_png(1024, 1024))

    assert fast.called
    assert result.model_id == "upscale-fast"
    assert result.cost_usd == pytest.approx(0.02)


@respx.mock
async def test_upscale_uses_conservative_with_prompt_above_one_megapixel(
    adapter: StabilityAdapter, make_png
) -> None:
    conservative = respx.post(f"{STABILITY_BASE_URL}/stable-image/upscale/conservative").respond(
        content=make_png(64, 64)
    )

    result = await adapter.upscale(make_png(1025, 1024), prompt="coffee cup print")

    body = conservative.calls.last.request.content
    assert b'name="prompt"' in body
    assert b"coffee cup print" in body
    assert result.model_id == "upscale-conservative"


@respx.mock
async def test_upscale_conservative_has_default_prompt(adapter: StabilityAdapter, make_png) -> None:
    route = respx.post(f"{STABILITY_BASE_URL}/stable-image/upscale/conservative").respond(
        content=make_png(64, 64)
    )

    await adapter.upscale(make_png(2048, 2048))

    assert b'name="prompt"' in route.calls.last.request.content


@respx.mock
async def test_stability_errors_are_provider_errors(adapter: StabilityAdapter, png: bytes) -> None:
    respx.post(f"{STABILITY_BASE_URL}/stable-image/upscale/fast").respond(
        400, json={"errors": ["image too large"]}
    )

    with pytest.raises(ProviderError) as info:
        await adapter.upscale(png)

    assert info.value.retryable is False
    assert KEY not in str(info.value)


def test_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STABILITY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="STABILITY_API_KEY"):
        StabilityAdapter.from_settings(Settings(_env_file=tmp_path / "x.env"))

    settings = Settings(_env_file=tmp_path / "x.env", stability_api_key=SecretStr(KEY))
    assert StabilityAdapter.from_settings(settings).estimate_cost("stable-image-core") is not None


def test_estimates_post_process_costs_from_the_price_table(adapter: StabilityAdapter) -> None:
    assert adapter.estimate_remove_background_cost() == pytest.approx(0.05)
    assert adapter.estimate_upscale_cost(1024, 1024) == pytest.approx(0.02)  # fits upscale/fast
    assert adapter.estimate_upscale_cost(1025, 1024) == pytest.approx(0.4)  # needs conservative
