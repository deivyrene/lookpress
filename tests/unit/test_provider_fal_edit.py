import base64
import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from lookpress.config import PriceTable, Settings
from lookpress.core.domain.generation import ProviderError
from lookpress.core.ports import ImageEditor, ReferenceImageEditor
from lookpress.infrastructure.providers.factory import build_image_editors
from lookpress.infrastructure.providers.fal import FAL_BASE_URL, NANO_BANANA_PRO_EDIT, FalImageEditor

PRICES = PriceTable(prices={"fal": {NANO_BANANA_PRO_EDIT: 0.15}})
EDIT_URL = f"{FAL_BASE_URL}/{NANO_BANANA_PRO_EDIT}"
RESULT_URL = "https://v3.fal.media/out.png"


@pytest.fixture
async def client():
    async with httpx.AsyncClient() as c:
        yield c


def test_fal_editor_satisfies_both_editor_ports(client: httpx.AsyncClient) -> None:
    editor = FalImageEditor(api_key="k", prices=PRICES, client=client)

    assert isinstance(editor, ImageEditor)
    assert isinstance(editor, ReferenceImageEditor)
    assert editor.default_model == NANO_BANANA_PRO_EDIT


@respx.mock
async def test_edit_references_sends_every_photo_as_a_data_uri(client: httpx.AsyncClient, png: bytes) -> None:
    route = respx.post(EDIT_URL).respond(json={"images": [{"url": RESULT_URL}], "description": "ok"})
    respx.get(RESULT_URL).respond(content=png)
    editor = FalImageEditor(api_key="fal-secret", prices=PRICES, client=client)

    image = await editor.edit_references(
        [(png, "image/png"), (b"\xff\xd8\xff\xe0jpeg", "image/jpeg")],
        "put them in a café",
        aspect_ratio="16:9",
        resolution="2K",
    )

    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Key fal-secret"
    body = json.loads(sent.content)
    assert body == {
        "prompt": "put them in a café",
        "image_urls": [
            f"data:image/png;base64,{base64.b64encode(png).decode()}",
            f"data:image/jpeg;base64,{base64.b64encode(b'\xff\xd8\xff\xe0jpeg').decode()}",
        ],
        "num_images": 1,
        "aspect_ratio": "16:9",
        "resolution": "2K",
        "output_format": "png",
    }
    assert image.data == png
    assert image.media_type == "image/png"
    assert image.provider == "fal"
    assert image.model_id == NANO_BANANA_PRO_EDIT
    assert image.cost_usd == pytest.approx(0.15)


@respx.mock
async def test_single_image_edit_keeps_the_input_ratio_by_default(
    client: httpx.AsyncClient, png: bytes
) -> None:
    route = respx.post(EDIT_URL).respond(json={"images": [{"url": RESULT_URL}]})
    respx.get(RESULT_URL).respond(content=png)
    editor = FalImageEditor(api_key="k", prices=PRICES, client=client)

    await editor.edit(png, "relight", media_type="image/png")

    body = json.loads(route.calls.last.request.content)
    assert body["aspect_ratio"] == "auto"
    assert len(body["image_urls"]) == 1


async def test_edit_references_needs_at_least_one_photo(client: httpx.AsyncClient) -> None:
    editor = FalImageEditor(api_key="k", prices=PRICES, client=client)

    with pytest.raises(ValueError, match="at least one"):
        await editor.edit_references([], "x")


@respx.mock
async def test_an_empty_result_is_a_provider_error(client: httpx.AsyncClient, png: bytes) -> None:
    respx.post(EDIT_URL).respond(json={"images": []})
    editor = FalImageEditor(api_key="k", prices=PRICES, client=client)

    with pytest.raises(ProviderError, match="no images"):
        await editor.edit(png, "x")


@respx.mock
async def test_errors_never_leak_the_key(client: httpx.AsyncClient, png: bytes) -> None:
    respx.post(EDIT_URL).respond(422, json={"detail": "bad image"})
    editor = FalImageEditor(api_key="fal-secret", prices=PRICES, client=client)

    with pytest.raises(ProviderError) as info:
        await editor.edit(png, "x")

    assert "fal-secret" not in str(info.value)
    assert info.value.retryable is False


def test_the_ui_editor_factory_does_not_offer_fal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=tmp_path / "x.env", fal_key=SecretStr("b"))

    assert build_image_editors(settings) == {}  # the marketing CLI builds its own fal editor
