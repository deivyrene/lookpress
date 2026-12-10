from pathlib import Path

import pytest

from lookpress.config import PriceTable, Settings, load_price_table


def test_shipped_price_table_covers_every_provider() -> None:
    table = load_price_table()

    assert table.price("openrouter", "google/gemini-nano-banana-2.1") == pytest.approx(0.052)
    for provider in ("openrouter", "xai", "stability", "fal"):
        assert table.models(provider), provider


def test_unknown_model_has_no_price() -> None:
    assert PriceTable(prices={"xai": {"a": 0.1}}).price("xai", "b") is None
    assert PriceTable(prices={}).price("nope", "b") is None


def test_price_table_rejects_negative_prices() -> None:
    with pytest.raises(ValueError):
        PriceTable(prices={"xai": {"a": -1}})


def test_settings_point_to_a_loadable_price_table(tmp_path: Path) -> None:
    custom = tmp_path / "prices.yaml"
    custom.write_text("xai:\n  grok: 0.5\n")

    settings = Settings(_env_file=tmp_path / "missing.env", price_table_path=custom)

    assert settings.price_table().price("xai", "grok") == 0.5
