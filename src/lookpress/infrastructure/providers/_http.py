"""Shared HTTP plumbing for provider adapters: error mapping and media sniffing."""

import base64
import time
from typing import Any

import httpx

from lookpress.core.domain.generation import ProviderError

DEFAULT_TIMEOUT = httpx.Timeout(180.0, connect=15.0)
_ERROR_BODY_LIMIT = 300


def is_retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


async def send(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    provider: str,
    model_id: str,
    **kwargs: Any,
) -> httpx.Response:
    """Send a request and translate transport/HTTP failures into `ProviderError`.

    Messages only carry the status and a truncated response body, never request headers.
    """
    try:
        response = await client.request(method, url, **kwargs)
    except httpx.TimeoutException as exc:
        raise ProviderError(provider, model_id, f"timeout: {type(exc).__name__}", retryable=True) from None
    except httpx.TransportError as exc:
        raise ProviderError(
            provider, model_id, f"network error: {type(exc).__name__}", retryable=True
        ) from None
    if response.is_error:
        raise ProviderError(
            provider,
            model_id,
            f"HTTP {response.status_code}: {response.text[:_ERROR_BODY_LIMIT]}",
            retryable=is_retryable_status(response.status_code),
            status_code=response.status_code,
        )
    return response


def sniff_media_type(data: bytes, default: str = "application/octet-stream") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    head = data[:256].lstrip().lower()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in head):
        return "image/svg+xml"
    return default


def to_data_url(data: bytes, media_type: str) -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode()}"


def malformed(provider: str, model_id: str, detail: str) -> ProviderError:
    return ProviderError(provider, model_id, f"unexpected response: {detail}", retryable=False)


class Stopwatch:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed(self) -> float:
        return round(time.perf_counter() - self._start, 3)
