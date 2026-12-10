"""Application settings loaded from environment variables and `.env`."""

from pathlib import Path

import yaml
from pydantic import BaseModel, NonNegativeFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROVIDER_KEYS = {
    "openrouter": "openrouter_api_key",
    "stability": "stability_api_key",
    "xai": "xai_api_key",
    "fal": "fal_key",
}

DEFAULT_PRICE_TABLE_PATH = Path(__file__).resolve().parent / "prices.yaml"


class PriceTable(BaseModel):
    """USD per output image, by provider and model/operation id."""

    prices: dict[str, dict[str, NonNegativeFloat]]

    def price(self, provider: str, model_id: str) -> float | None:
        return self.prices.get(provider, {}).get(model_id)

    def models(self, provider: str) -> list[str]:
        return list(self.prices.get(provider, {}))


def load_price_table(path: Path = DEFAULT_PRICE_TABLE_PATH) -> PriceTable:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return PriceTable(prices=data)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: SecretStr | None = None
    stability_api_key: SecretStr | None = None
    xai_api_key: SecretStr | None = None
    fal_key: SecretStr | None = None

    daily_budget_usd: float = 5.0
    max_concurrent_ai_edits: PositiveInt = 3  # AI edits of one web set in flight at once
    price_table_path: Path = DEFAULT_PRICE_TABLE_PATH
    data_dir: Path = Path("data")
    brand_kit_path: Path | None = None  # None: the bundled default brand kit

    @property
    def database_path(self) -> Path:
        return self.data_dir / "studio.db"

    def configured_providers(self) -> set[str]:
        return {name for name, field in _PROVIDER_KEYS.items() if getattr(self, field) is not None}

    def price_table(self) -> PriceTable:
        return load_price_table(self.price_table_path)
