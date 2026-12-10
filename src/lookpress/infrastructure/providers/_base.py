"""Common constructor/lifecycle for HTTP provider adapters."""

from typing import ClassVar, Self

import httpx

from lookpress.config import PriceTable, Settings
from lookpress.core.domain.generation import ModelInfo
from lookpress.infrastructure.providers._http import DEFAULT_TIMEOUT


class HttpAdapter:
    provider: ClassVar[str]
    key_field: ClassVar[str]  # Settings attribute holding the API key
    key_env: ClassVar[str]  # env var name, for error messages only

    def __init__(self, api_key: str, prices: PriceTable, client: httpx.AsyncClient | None = None) -> None:
        self._api_key = api_key
        self._prices = prices
        self._client = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT)

    @classmethod
    def from_settings(cls, settings: Settings, client: httpx.AsyncClient | None = None) -> Self:
        secret = getattr(settings, cls.key_field)
        if secret is None:
            raise ValueError(f"{cls.key_env} is not configured")
        return cls(api_key=secret.get_secret_value(), prices=settings.price_table(), client=client)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    async def aclose(self) -> None:
        await self._client.aclose()

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        price = self._prices.price(self.provider, model_id)
        return price * n if price is not None else None

    def _model_info(self, model_id: str, name: str | None = None) -> ModelInfo:
        return ModelInfo(
            id=model_id,
            provider=self.provider,
            name=name,
            price_per_image_usd=self._prices.price(self.provider, model_id),
        )
