from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from lookpress.config import Settings
from lookpress.core.domain import Design, Variant
from lookpress.core.ports import CostLedger, GenerationRepository
from lookpress.infrastructure.persistence.sqlite_repo import (
    SqliteCostLedger,
    SqliteGenerationRepository,
)
from lookpress.infrastructure.storage.local_fs import LocalFsStorage


@pytest.fixture
def storage(tmp_path: Path) -> LocalFsStorage:
    return LocalFsStorage(tmp_path / "data")


@pytest.fixture
def repo(tmp_path: Path, storage: LocalFsStorage) -> SqliteGenerationRepository:
    return SqliteGenerationRepository(tmp_path / "studio.db", storage)


def _design(**kw) -> Design:
    variants = [
        Variant(model_id="m1", provider="openrouter", image_bytes=b"one", cost_usd=0.04, latency_s=1.5),
        Variant(model_id="core", provider="stability", image_bytes=b"two", cost_usd=None, latency_s=2.0),
    ]
    return Design(prompt="a fox", profile_id="dtf", template_id="retro", variants=variants, **kw)


def test_implements_ports(repo: SqliteGenerationRepository, tmp_path: Path) -> None:
    assert isinstance(repo, GenerationRepository)
    assert isinstance(SqliteCostLedger(tmp_path / "l.db", daily_budget_usd=1), CostLedger)


def test_saves_and_restores_history_with_files_on_disk(
    repo: SqliteGenerationRepository, storage: LocalFsStorage
) -> None:
    design = _design()

    repo.save(design)
    loaded = repo.get(design.id)

    assert loaded is not None
    assert (loaded.prompt, loaded.profile_id, loaded.template_id) == ("a fox", "dtf", "retro")
    assert loaded.created_at == design.created_at
    assert [v.id for v in loaded.variants] == [v.id for v in design.variants]
    first, second = loaded.variants
    assert (first.provider, first.model_id, first.cost_usd, first.latency_s) == (
        "openrouter",
        "m1",
        0.04,
        1.5,
    )
    assert second.cost_usd is None
    assert first.image_bytes is None
    assert first.image_path is not None and storage.load(str(first.image_path)) == b"one"
    assert loaded.total_cost_usd == pytest.approx(0.04)


def test_get_unknown_design_returns_none(repo: SqliteGenerationRepository) -> None:
    assert repo.get("missing") is None


def test_saving_again_updates_favorites_without_duplicating_files(
    repo: SqliteGenerationRepository, tmp_path: Path
) -> None:
    design = _design()
    repo.save(design)
    loaded = repo.get(design.id)
    assert loaded is not None
    loaded.variants[0] = loaded.variants[0].toggle_favorite()

    repo.save(loaded)

    again = repo.get(design.id)
    assert again is not None
    assert [v.favorite for v in again.variants] == [True, False]
    assert len(list((tmp_path / "data").rglob("*.png"))) == 2


def test_set_favorite_toggles_a_single_variant(repo: SqliteGenerationRepository) -> None:
    design = _design()
    repo.save(design)

    repo.set_favorite(design.variants[1].id, True)

    loaded = repo.get(design.id)
    assert loaded is not None
    assert [v.favorite for v in loaded.favorites] == [True]


def test_list_recent_is_newest_first_and_limited(repo: SqliteGenerationRepository) -> None:
    old = _design(created_at=datetime(2026, 1, 1, tzinfo=UTC))
    new = _design(created_at=datetime(2026, 2, 1, tzinfo=UTC))
    repo.save(old)
    repo.save(new)

    assert [d.id for d in repo.list_recent()] == [new.id, old.id]
    assert [d.id for d in repo.list_recent(limit=1)] == [new.id]
    assert len(repo.list_recent()[0].variants) == 2


def test_variant_already_on_disk_keeps_its_path(repo: SqliteGenerationRepository, tmp_path: Path) -> None:
    path = tmp_path / "existing.png"
    path.write_bytes(b"x")
    design = Design(prompt="p", variants=[Variant(model_id="m", provider="p", image_path=path, latency_s=1)])

    repo.save(design)

    loaded = repo.get(design.id)
    assert loaded is not None and loaded.variants[0].image_path == path


# --- cost ledger -----------------------------------------------------------------------


class Clock:
    def __init__(self, day: date) -> None:
        self.day = day

    def __call__(self) -> date:
        return self.day


def test_ledger_sums_spend_per_day_and_reports_remaining(tmp_path: Path) -> None:
    clock = Clock(date(2026, 11, 14))
    ledger = SqliteCostLedger(tmp_path / "studio.db", daily_budget_usd=1.0, today=clock)

    ledger.record(provider="openrouter", model_id="m1", cost_usd=0.25)
    ledger.record(provider="stability", model_id="upscale", cost_usd=0.5)

    assert ledger.spent_on(date(2026, 11, 14)) == pytest.approx(0.75)
    assert ledger.remaining_today() == pytest.approx(0.25)


def test_ledger_resets_on_a_new_day(tmp_path: Path) -> None:
    clock = Clock(date(2026, 11, 14))
    ledger = SqliteCostLedger(tmp_path / "studio.db", daily_budget_usd=1.0, today=clock)
    ledger.record(provider="p", model_id="m", cost_usd=0.9)

    clock.day = date(2026, 11, 15)

    assert ledger.remaining_today() == pytest.approx(1.0)
    assert ledger.spent_on(date(2026, 11, 14)) == pytest.approx(0.9)


def test_ledger_persists_across_instances(tmp_path: Path) -> None:
    clock = Clock(date(2026, 11, 14))
    SqliteCostLedger(tmp_path / "studio.db", daily_budget_usd=1.0, today=clock).record(
        provider="p", model_id="m", cost_usd=1.2
    )

    ledger = SqliteCostLedger(tmp_path / "studio.db", daily_budget_usd=1.0, today=clock)

    assert ledger.remaining_today() == pytest.approx(-0.2)


def test_ledger_rejects_negative_costs(tmp_path: Path) -> None:
    ledger = SqliteCostLedger(tmp_path / "studio.db", daily_budget_usd=1.0)

    with pytest.raises(ValueError):
        ledger.record(provider="p", model_id="m", cost_usd=-1)


def test_ledger_and_repo_can_share_one_database(tmp_path: Path, storage: LocalFsStorage) -> None:
    db = tmp_path / "studio.db"
    repo = SqliteGenerationRepository(db, storage)
    ledger = SqliteCostLedger(db, daily_budget_usd=2.0)

    repo.save(_design())
    ledger.record(provider="p", model_id="m", cost_usd=0.5)

    assert len(repo.list_recent()) == 1
    assert ledger.remaining_today() == pytest.approx(1.5)


def test_ledger_from_settings_uses_daily_budget(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, daily_budget_usd=3.0, data_dir=tmp_path / "data")

    ledger = SqliteCostLedger.from_settings(settings)

    assert ledger.remaining_today() == pytest.approx(3.0)
    assert (tmp_path / "data" / "studio.db").is_file()
