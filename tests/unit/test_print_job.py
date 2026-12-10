from pathlib import Path

import pytest
from PIL import Image

from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.infrastructure.storage.local_fs import LocalFsStorage
from lookpress.printing.print_job import PreparePrintJob


@pytest.fixture
def job(tmp_path: Path) -> PreparePrintJob:
    return PreparePrintJob(load_profile_registry(), LocalFsStorage(tmp_path))


async def test_saves_the_print_file_and_returns_report_and_tee_mockups(
    job: PreparePrintJob, make_png
) -> None:
    result = await job(make_png(64, 64, "RGBA"), "dtf", name="fox")

    saved = Path(result.file_ref)
    assert saved.read_bytes() == result.print_result.data
    assert saved.suffix == ".png"
    assert result.print_result.report.profile_id == "dtf"
    # no paid ports configured: the pipeline warns instead of failing
    assert any("background" in w.lower() for w in result.print_result.warnings)
    assert [m.mockup_id for m in result.mockups] == ["tshirt_white", "tshirt_black", "tshirt_red"]
    assert all(isinstance(m.image, Image.Image) for m in result.mockups)


async def test_sublimation_gets_the_mug_mockup(job: PreparePrintJob, make_png) -> None:
    result = await job(make_png(170, 70), "sublimation")

    assert [m.mockup_id for m in result.mockups] == ["mug_white"]
    assert (result.print_result.width, result.print_result.height) == (2550, 1050)


async def test_unknown_profile_raises(job: PreparePrintJob, make_png) -> None:
    with pytest.raises(KeyError):
        await job(make_png(), "nope")


async def test_passes_paid_ports_and_ledger_to_the_pipeline(tmp_path: Path, make_png) -> None:
    class Remover:
        provider = "stability"
        calls = 0

        async def remove_background(self, image: bytes):
            from lookpress.core.domain.generation import GeneratedImage

            Remover.calls += 1
            return GeneratedImage(image, "image/png", "stability", "remove-background", 0.05, 0.1)

    class Ledger:
        def __init__(self) -> None:
            self.entries: list = []

        def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
            self.entries.append((provider, model_id, cost_usd))

        def spent_on(self, day) -> float:
            return 0.0

        def remaining_today(self) -> float:
            return 5.0

    ledger = Ledger()
    job = PreparePrintJob(
        load_profile_registry(), LocalFsStorage(tmp_path), background_remover=Remover(), ledger=ledger
    )

    result = await job(make_png(64, 64, "RGBA"), "dtf")

    assert Remover.calls == 1
    assert ("stability", "remove-background", 0.05) in ledger.entries
    assert result.print_result.cost_usd == pytest.approx(0.05)


class _BudgetLedger:
    def __init__(self, remaining: float) -> None:
        self.remaining = remaining
        self.entries: list = []

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        self.entries.append((provider, model_id, cost_usd))

    def spent_on(self, day) -> float:
        return 0.0

    def remaining_today(self) -> float:
        return self.remaining


class _PricedStability:
    """Remover + upscaler that must never be called when the budget does not fit."""

    provider = "stability"

    def __init__(self) -> None:
        self.calls = 0

    def estimate_remove_background_cost(self) -> float:
        return 0.05

    def estimate_upscale_cost(self, width: int, height: int) -> float:
        return 0.02 if width * height <= 1024 * 1024 else 0.40

    async def remove_background(self, image: bytes):
        self.calls += 1
        raise AssertionError("must not be called")

    async def upscale(self, image: bytes, *, prompt: str | None = None):
        self.calls += 1
        raise AssertionError("must not be called")


def test_estimates_remove_bg_plus_every_needed_upscale_pass(make_png) -> None:
    from lookpress.printing.prepare_for_print import PrintOptions
    from lookpress.printing.print_job import estimate_post_process_cost

    port = _PricedStability()
    dtf = load_profile_registry().get("dtf")

    # 1024 -> 4096 (fast, $0.02) -> 16384 (conservative, $0.40): two passes to reach 4500px
    cost = estimate_post_process_cost(
        (1024, 1024), dtf, background_remover=port, upscaler=port, options=PrintOptions()
    )

    assert cost == pytest.approx(0.05 + 0.02 + 0.40)


async def test_raises_budget_exceeded_before_any_paid_step(tmp_path: Path, make_png) -> None:
    from lookpress.core.application.generate_variants import BudgetExceededError

    port = _PricedStability()
    job = PreparePrintJob(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=port,
        upscaler=port,
        ledger=_BudgetLedger(remaining=0.03),
    )

    with pytest.raises(BudgetExceededError):
        await job(make_png(1024, 1024, "RGBA"), "dtf")
    assert port.calls == 0


async def test_mockup_failure_still_returns_the_paid_print_file(
    job: PreparePrintJob, make_png, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lookpress.printing import print_job as module

    def broken(*args, **kwargs):
        raise OSError("template unreadable")

    monkeypatch.setattr(module, "render_mockup", broken)

    result = await job(make_png(64, 64, "RGBA"), "dtf")

    assert Path(result.file_ref).is_file()
    assert result.mockups == []
    assert any("mockup" in w and "template unreadable" in w for w in result.warnings)


async def test_mockups_render_off_the_event_loop(
    job: PreparePrintJob, make_png, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from lookpress.printing import print_job as module

    threads: list[int] = []
    original = module.render_mockup

    def spy(*args, **kwargs):
        threads.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "render_mockup", spy)

    await job(make_png(64, 64, "RGBA"), "dtf")

    assert threads and threading.get_ident() not in threads
