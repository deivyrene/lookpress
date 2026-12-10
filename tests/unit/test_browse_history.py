from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from lookpress.core.application.history import BrowseHistory
from lookpress.core.domain import Design, Variant
from lookpress.infrastructure.persistence.sqlite_repo import SqliteGenerationRepository
from lookpress.infrastructure.storage.local_fs import LocalFsStorage


class FakeLedger:
    def __init__(self, spent: float, budget: float) -> None:
        self.spent, self.budget = spent, budget

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        self.spent += cost_usd

    def spent_on(self, day: date) -> float:
        return self.spent

    def remaining_today(self) -> float:
        return self.budget - self.spent


@pytest.fixture
def repo(tmp_path: Path) -> SqliteGenerationRepository:
    return SqliteGenerationRepository(tmp_path / "db.sqlite", LocalFsStorage(tmp_path))


def _variant(model: str, cost: float | None = 0.05, favorite: bool = False) -> Variant:
    return Variant(
        model_id=model,
        provider="openrouter",
        image_bytes=b"png",
        cost_usd=cost,
        latency_s=1.5,
        favorite=favorite,
    )


def _design(prompt: str, *variants: Variant, day: int = 1) -> Design:
    return Design(
        prompt=prompt,
        profile_id="dtf",
        template_id="sticker",
        variants=list(variants),
        created_at=datetime(2026, 11, day, 12, tzinfo=UTC),
    )


def test_rows_list_one_line_per_variant_newest_first(repo: SqliteGenerationRepository) -> None:
    repo.save(_design("old fox", _variant("m1"), day=1))
    repo.save(_design("new owl", _variant("m1"), _variant("m2", cost=None, favorite=True), day=2))

    rows = BrowseHistory(repo, FakeLedger(0, 5)).rows()

    assert [(r.prompt, r.model_id, r.cost_usd, r.favorite) for r in rows] == [
        ("new owl", "m1", 0.05, False),
        ("new owl", "m2", None, True),
        ("old fox", "m1", 0.05, False),
    ]
    assert rows[0].profile_id == "dtf"
    assert rows[0].provider == "openrouter"
    assert rows[0].created_at == datetime(2026, 11, 2, 12, tzinfo=UTC)


def test_gallery_items_carry_the_image_path_and_can_filter_favorites(
    repo: SqliteGenerationRepository,
) -> None:
    repo.save(_design("fox", _variant("m1"), _variant("m2", favorite=True)))
    history = BrowseHistory(repo, FakeLedger(0, 5))

    items = history.gallery()
    favorites = history.gallery(favorites_only=True)

    assert len(items) == 2
    assert all(item.image_path.read_bytes() == b"png" for item in items)
    assert [f.model_id for f in favorites] == ["m2"]


def test_toggle_favorite_flips_and_persists(repo: SqliteGenerationRepository) -> None:
    variant = _variant("m1")
    repo.save(_design("fox", variant))
    history = BrowseHistory(repo, FakeLedger(0, 5))

    assert history.toggle_favorite(variant.id) is True
    assert history.gallery()[0].favorite is True
    assert history.toggle_favorite(variant.id) is False
    assert history.gallery()[0].favorite is False


def test_toggle_unknown_variant_raises(repo: SqliteGenerationRepository) -> None:
    with pytest.raises(KeyError):
        BrowseHistory(repo, FakeLedger(0, 5)).toggle_favorite("nope")


def test_spend_summary_reports_spent_remaining_and_budget(repo: SqliteGenerationRepository) -> None:
    summary = BrowseHistory(repo, FakeLedger(spent=1.25, budget=5.0)).spend()

    assert summary.spent_today_usd == pytest.approx(1.25)
    assert summary.remaining_today_usd == pytest.approx(3.75)
    assert summary.daily_budget_usd == pytest.approx(5.0)
