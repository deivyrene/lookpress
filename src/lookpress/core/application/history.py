"""Use case: browse past generations (gallery, history table, favorites, daily spend)."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from lookpress.core.ports import CostLedger, GenerationRepository

DEFAULT_LIMIT = 200


@dataclass(frozen=True)
class HistoryRow:
    design_id: str
    variant_id: str
    created_at: datetime
    prompt: str
    profile_id: str | None
    template_id: str | None
    provider: str
    model_id: str
    cost_usd: float | None
    latency_s: float
    favorite: bool
    image_path: Path | None


@dataclass(frozen=True)
class SpendSummary:
    spent_today_usd: float
    remaining_today_usd: float

    @property
    def daily_budget_usd(self) -> float:
        return self.spent_today_usd + self.remaining_today_usd


class BrowseHistory:
    def __init__(
        self,
        repository: GenerationRepository,
        ledger: CostLedger,
        *,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._repository = repository
        self._ledger = ledger
        self._today = today

    def rows(self, limit: int = DEFAULT_LIMIT) -> list[HistoryRow]:
        """One row per variant, newest design first, variants in generation order."""
        return [
            HistoryRow(
                design_id=design.id,
                variant_id=variant.id,
                created_at=design.created_at,
                prompt=design.prompt,
                profile_id=design.profile_id,
                template_id=design.template_id,
                provider=variant.provider,
                model_id=variant.model_id,
                cost_usd=variant.cost_usd,
                latency_s=variant.latency_s,
                favorite=variant.favorite,
                image_path=variant.image_path,
            )
            for design in self._repository.list_recent(limit)
            for variant in design.variants
        ]

    def gallery(self, *, favorites_only: bool = False, limit: int = DEFAULT_LIMIT) -> list[HistoryRow]:
        return [
            r for r in self.rows(limit) if r.image_path is not None and (r.favorite or not favorites_only)
        ]

    def toggle_favorite(self, variant_id: str, *, limit: int = DEFAULT_LIMIT) -> bool:
        """Flip a variant's favorite flag among the recent history; returns the new value."""
        row = next((r for r in self.rows(limit) if r.variant_id == variant_id), None)
        if row is None:
            raise KeyError(f"unknown variant: {variant_id}")
        self._repository.set_favorite(variant_id, not row.favorite)
        return not row.favorite

    def spend(self) -> SpendSummary:
        return SpendSummary(
            spent_today_usd=self._ledger.spent_on(self._today()),
            remaining_today_usd=self._ledger.remaining_today(),
        )
