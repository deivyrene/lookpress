from datetime import date

import pytest

from lookpress.core.application.generate_variants import BudgetExceededError
from lookpress.core.application.marketing_shot import MarketingShot, MarketingShotRequest
from lookpress.core.domain.generation import GeneratedImage


class FakeEditor:
    provider = "fal"
    default_model = "fal-ai/nano-banana-pro/edit"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def edit_references(
        self, images, instruction, *, model_id=None, aspect_ratio=None, resolution=None
    ):
        self.calls.append(
            {
                "images": list(images),
                "instruction": instruction,
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
            }
        )
        return GeneratedImage(b"out", "image/png", "fal", self.default_model, cost_usd=0.15, latency_s=1.0)

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return 0.15 * n


class FakeLedger:
    def __init__(self, remaining: float) -> None:
        self.remaining = remaining
        self.records: list[tuple[str, str, float]] = []

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        self.records.append((provider, model_id, cost_usd))

    def spent_on(self, day: date) -> float:
        return 0.0

    def remaining_today(self) -> float:
        return self.remaining


def _request(**overrides) -> MarketingShotRequest:
    values = {
        "instruction": "a warm café photo",
        "images": [(b"photo-1", "image/png"), (b"photo-2", "image/jpeg")],
        "aspect_ratio": "16:9",
        "resolution": "2K",
    }
    return MarketingShotRequest(**(values | overrides))


async def test_runs_the_editor_with_every_photo_and_records_the_cost() -> None:
    editor, ledger = FakeEditor(), FakeLedger(remaining=5.0)

    image = await MarketingShot(editor, ledger=ledger).run(_request())

    assert image.data == b"out"
    [call] = editor.calls
    assert call["images"] == [(b"photo-1", "image/png"), (b"photo-2", "image/jpeg")]
    assert call["instruction"] == "a warm café photo"
    assert (call["aspect_ratio"], call["resolution"]) == ("16:9", "2K")
    assert ledger.records == [("fal", "fal-ai/nano-banana-pro/edit", 0.15)]


async def test_refuses_to_spend_beyond_the_daily_budget() -> None:
    editor = FakeEditor()

    with pytest.raises(BudgetExceededError):
        await MarketingShot(editor, ledger=FakeLedger(remaining=0.10)).run(_request())

    assert editor.calls == []


async def test_works_without_a_ledger() -> None:
    image = await MarketingShot(FakeEditor()).run(_request(images=[(b"p", "image/png")]))

    assert image.cost_usd == pytest.approx(0.15)
