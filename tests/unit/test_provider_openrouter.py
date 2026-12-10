import base64
import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from lookpress.config import PriceTable, Settings
from lookpress.core.domain.generation import GenerationRequest, ProviderError
from lookpress.core.ports import ImageEditor, ImageGenerator
from lookpress.infrastructure.providers.openrouter import (
    OPENROUTER_BASE_URL,
    STATIC_MODELS,
    OpenRouterImageEditor,
    OpenRouterImageGenerator,
)

KEY = "sk-or-test-secret"
PRICES = PriceTable(prices={"openrouter": {"google/gemini-nano-banana-2.1": 0.052}})


@pytest.fixture
async def client():
    async with httpx.AsyncClient() as c:
        yield c


def _generator(client: httpx.AsyncClient) -> OpenRouterImageGenerator:
    return OpenRouterImageGenerator(api_key=KEY, prices=PRICES, client=client)


def test_adapters_satisfy_ports(client: httpx.AsyncClient) -> None:
    assert isinstance(_generator(client), ImageGenerator)
    assert isinstance(OpenRouterImageEditor(api_key=KEY, prices=PRICES, client=client), ImageEditor)


@respx.mock
async def test_generate_posts_images_endpoint_and_reads_usage_cost(
    client: httpx.AsyncClient, png: bytes, png_b64: str
) -> None:
    route = respx.post(f"{OPENROUTER_BASE_URL}/images").respond(
        json={
            "data": [{"b64_json": png_b64, "media_type": "image/png"}],
            "usage": {"cost": 0.0521},
        }
    )

    images = await _generator(client).generate(
        GenerationRequest(prompt="a fox", model_id="google/gemini-nano-banana-2.1", aspect_ratio="1:1")
    )

    sent = route.calls.last.request
    assert sent.headers["Authorization"] == f"Bearer {KEY}"
    body = json.loads(sent.content)
    assert body["model"] == "google/gemini-nano-banana-2.1"
    assert body["prompt"] == "a fox"
    assert body["n"] == 1
    assert body["aspect_ratio"] == "1:1"
    assert body["resolution"] == "2K"  # curated default param for this model
    [image] = images
    assert image.data == png
    assert image.media_type == "image/png"
    assert image.cost_usd == pytest.approx(0.0521)
    assert image.provider == "openrouter"
    assert image.model_id == "google/gemini-nano-banana-2.1"
    assert image.latency_s >= 0


@respx.mock
async def test_generate_fans_out_one_request_per_image(client: httpx.AsyncClient, png_b64: str) -> None:
    # Some models (e.g. Nano Banana via Google) reject n>1, so n images = n requests with n=1.
    route = respx.post(f"{OPENROUTER_BASE_URL}/images").respond(
        json={"data": [{"b64_json": png_b64}], "usage": {"cost": 0.05}}
    )

    images = await _generator(client).generate(
        GenerationRequest(prompt="p", model_id="google/gemini-nano-banana-2.1", n=3)
    )

    assert route.call_count == 3
    assert all(json.loads(call.request.content)["n"] == 1 for call in route.calls)
    assert [i.cost_usd for i in images] == [pytest.approx(0.05)] * 3


@respx.mock
async def test_generate_splits_reported_cost_across_images(client: httpx.AsyncClient, png_b64: str) -> None:
    respx.post(f"{OPENROUTER_BASE_URL}/images").respond(
        json={"data": [{"b64_json": png_b64}, {"b64_json": png_b64}], "usage": {"cost": 0.1}}
    )

    images = await _generator(client).generate(GenerationRequest(prompt="p", model_id="x/y"))

    assert [i.cost_usd for i in images] == [pytest.approx(0.05), pytest.approx(0.05)]


@respx.mock
async def test_generate_without_usage_leaves_cost_unknown(client: httpx.AsyncClient, png_b64: str) -> None:
    respx.post(f"{OPENROUTER_BASE_URL}/images").respond(json={"data": [{"b64_json": png_b64}]})

    [image] = await _generator(client).generate(GenerationRequest(prompt="p", model_id="x/y"))

    assert image.cost_usd is None


@respx.mock
async def test_svg_output_keeps_vector_media_type(client: httpx.AsyncClient) -> None:
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'/>"
    respx.post(f"{OPENROUTER_BASE_URL}/images").respond(
        json={"data": [{"b64_json": base64.b64encode(svg).decode(), "media_type": "image/svg+xml"}]}
    )

    [image] = await _generator(client).generate(
        GenerationRequest(prompt="p", model_id="recraft/recraft-v4.1-pro-vector")
    )

    assert image.media_type == "image/svg+xml"
    assert image.data == svg


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (503, True), (400, False), (401, False)])
@respx.mock
async def test_http_errors_become_provider_errors_without_leaking_key(
    client: httpx.AsyncClient, status: int, retryable: bool
) -> None:
    respx.post(f"{OPENROUTER_BASE_URL}/images").respond(status, json={"error": {"message": "nope"}})

    with pytest.raises(ProviderError) as info:
        await _generator(client).generate(GenerationRequest(prompt="p", model_id="x/y"))

    assert info.value.retryable is retryable
    assert info.value.status_code == status
    assert KEY not in str(info.value)


@respx.mock
async def test_timeouts_are_retryable_provider_errors(client: httpx.AsyncClient) -> None:
    respx.post(f"{OPENROUTER_BASE_URL}/images").mock(side_effect=httpx.ReadTimeout("slow"))

    with pytest.raises(ProviderError) as info:
        await _generator(client).generate(GenerationRequest(prompt="p", model_id="x/y"))

    assert info.value.retryable is True


@respx.mock
async def test_list_models_reads_live_catalog(client: httpx.AsyncClient) -> None:
    respx.get(f"{OPENROUTER_BASE_URL}/images/models").respond(
        json={"data": [{"id": "google/gemini-nano-banana-2.1", "name": "Nano Banana"}, {"id": "a/b"}]}
    )

    models = await _generator(client).list_models()

    assert [m.id for m in models] == ["google/gemini-nano-banana-2.1", "a/b"]
    assert models[0].name == "Nano Banana"
    assert models[0].price_per_image_usd == pytest.approx(0.052)
    assert models[1].price_per_image_usd is None


@respx.mock
async def test_list_models_falls_back_to_static_list_on_failure(client: httpx.AsyncClient) -> None:
    respx.get(f"{OPENROUTER_BASE_URL}/images/models").respond(500)

    models = await _generator(client).list_models()

    assert [m.id for m in models] == list(STATIC_MODELS)


def test_estimate_cost_uses_price_table(client: httpx.AsyncClient) -> None:
    generator = _generator(client)

    assert generator.estimate_cost("google/gemini-nano-banana-2.1", 3) == pytest.approx(0.156)
    assert generator.estimate_cost("unknown/model", 1) is None


@respx.mock
async def test_edit_sends_input_image_as_data_url_reference(
    client: httpx.AsyncClient, png: bytes, png_b64: str
) -> None:
    route = respx.post(f"{OPENROUTER_BASE_URL}/images").respond(
        json={"data": [{"b64_json": png_b64}], "usage": {"cost": 0.04}}
    )
    editor = OpenRouterImageEditor(api_key=KEY, prices=PRICES, client=client)

    image = await editor.edit(png, "put it on a black t-shirt")

    body = json.loads(route.calls.last.request.content)
    assert body["model"] == "google/gemini-nano-banana-2.1"
    assert body["prompt"] == "put it on a black t-shirt"
    [ref] = body["input_references"]
    assert ref["type"] == "image_url"
    assert ref["image_url"]["url"] == f"data:image/png;base64,{png_b64}"
    assert image.cost_usd == pytest.approx(0.04)
    assert image.data == png


def test_from_settings_requires_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterImageGenerator.from_settings(Settings(_env_file=tmp_path / "missing.env"))

    settings = Settings(_env_file=tmp_path / "missing.env", openrouter_api_key=SecretStr(KEY))
    assert isinstance(OpenRouterImageGenerator.from_settings(settings), OpenRouterImageGenerator)
    assert isinstance(OpenRouterImageEditor.from_settings(settings), OpenRouterImageEditor)


def test_editor_exposes_its_default_model_for_estimates(client: httpx.AsyncClient) -> None:
    editor = OpenRouterImageEditor(api_key=KEY, prices=PRICES, client=client)

    assert editor.default_model == "google/gemini-nano-banana-2.1"
    assert editor.estimate_cost(editor.default_model) == pytest.approx(0.052)


@respx.mock
async def test_edit_requests_the_model_default_resolution(
    client: httpx.AsyncClient, png: bytes, png_b64: str
) -> None:
    route = respx.post(f"{OPENROUTER_BASE_URL}/images").respond(json={"data": [{"b64_json": png_b64}]})
    editor = OpenRouterImageEditor(api_key=KEY, prices=PRICES, client=client)

    await editor.edit(png, "relight")

    assert json.loads(route.calls.last.request.content)["resolution"] == "2K"


@respx.mock
async def test_edit_sends_the_target_aspect_ratio_only_when_given(
    client: httpx.AsyncClient, png: bytes, png_b64: str
) -> None:
    route = respx.post(f"{OPENROUTER_BASE_URL}/images").respond(json={"data": [{"b64_json": png_b64}]})
    editor = OpenRouterImageEditor(api_key=KEY, prices=PRICES, client=client)

    await editor.edit(png, "lifestyle", aspect_ratio="4:3")
    assert json.loads(route.calls.last.request.content)["aspect_ratio"] == "4:3"

    await editor.edit(png, "relight")
    assert "aspect_ratio" not in json.loads(route.calls.last.request.content)
