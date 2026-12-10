from pathlib import Path

import pytest

from lookpress.config import Settings

KEYS = ("OPENROUTER_API_KEY", "STABILITY_API_KEY", "XAI_API_KEY", "FAL_KEY")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)


def test_loads_provider_keys_from_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=sk-or-123\nFAL_KEY=fal-456\n")

    settings = Settings(_env_file=env)

    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "sk-or-123"
    assert settings.fal_key is not None
    assert settings.fal_key.get_secret_value() == "fal-456"


def test_missing_keys_are_none_not_errors(tmp_path: Path) -> None:
    settings = Settings(_env_file=tmp_path / "missing.env")

    assert settings.stability_api_key is None
    assert settings.xai_api_key is None


def test_keys_never_leak_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-super-secret")

    settings = Settings(_env_file=tmp_path / "missing.env")

    assert "xai-super-secret" not in repr(settings)
    assert "xai-super-secret" not in str(settings.model_dump())


def test_configured_providers_lists_only_those_with_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "a")
    monkeypatch.setenv("FAL_KEY", "b")

    settings = Settings(_env_file=tmp_path / "missing.env")

    assert settings.configured_providers() == {"openrouter", "fal"}


def test_daily_budget_defaults_and_can_be_overridden(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert Settings(_env_file=tmp_path / "missing.env").daily_budget_usd == 5.0

    monkeypatch.setenv("DAILY_BUDGET_USD", "2.5")

    assert Settings(_env_file=tmp_path / "missing.env").daily_budget_usd == 2.5


def test_data_dir_defaults_to_local_data_folder(tmp_path: Path) -> None:
    settings = Settings(_env_file=tmp_path / "missing.env")

    assert settings.data_dir == Path("data")
    assert settings.database_path == Path("data") / "studio.db"


def test_ai_edit_concurrency_defaults_to_three_and_can_be_overridden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert Settings(_env_file=tmp_path / "missing.env").max_concurrent_ai_edits == 3

    monkeypatch.setenv("MAX_CONCURRENT_AI_EDITS", "1")

    assert Settings(_env_file=tmp_path / "missing.env").max_concurrent_ai_edits == 1
