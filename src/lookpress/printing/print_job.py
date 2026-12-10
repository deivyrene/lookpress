"""Use case: prepare a generated design for print, store the file and render product mockups."""

import asyncio
import io
from dataclasses import dataclass, field

from PIL import Image

from lookpress.core.application.generate_variants import BudgetExceededError
from lookpress.core.domain import OutputProfile, ProfileRegistry
from lookpress.core.ports import AssetStorage, BackgroundRemover, CostLedger, Upscaler
from lookpress.printing.mockups import MockupCatalog, load_mockup_catalog, render_mockup
from lookpress.printing.prepare_for_print import PrintOptions, PrintResult, prepare_for_print

# Assumed growth of one provider upscale pass (Stability fast/conservative are 4x).
UPSCALE_FACTOR = 4


@dataclass(frozen=True)
class MockupPreview:
    mockup_id: str
    name: str
    image: Image.Image


@dataclass(frozen=True)
class PrintJob:
    print_result: PrintResult
    file_ref: str
    mockups: list[MockupPreview]
    warnings: list[str] = field(default_factory=list)


def estimate_post_process_cost(
    size: tuple[int, int],
    profile: OutputProfile,
    *,
    background_remover: BackgroundRemover | None,
    upscaler: Upscaler | None,
    options: PrintOptions,
) -> float:
    """Expected USD of the paid steps (remove-bg + upscale passes) for an input of `size`.

    Ports that cannot price themselves (no `estimate_*_cost` method, or an unknown price)
    contribute nothing, like unpriced generation models.
    """
    total = 0.0
    if "remove_background" in profile.post_process and background_remover is not None:
        estimate = getattr(background_remover, "estimate_remove_background_cost", None)
        total += (estimate() if estimate else None) or 0.0
    target = profile.long_side_px
    if "upscale" in profile.post_process and upscaler is not None and target is not None:
        estimate = getattr(upscaler, "estimate_upscale_cost", None)
        width, height = size
        for _ in range(options.max_upscale_passes):
            if max(width, height) >= target:
                break
            total += (estimate(width, height) if estimate else None) or 0.0
            width, height = width * UPSCALE_FACTOR, height * UPSCALE_FACTOR
    return total


class PreparePrintJob:
    def __init__(
        self,
        profiles: ProfileRegistry,
        storage: AssetStorage,
        *,
        background_remover: BackgroundRemover | None = None,
        upscaler: Upscaler | None = None,
        ledger: CostLedger | None = None,
        mockups: MockupCatalog | None = None,
        options: PrintOptions | None = None,
    ) -> None:
        self._profiles = profiles
        self._storage = storage
        self._background_remover = background_remover
        self._upscaler = upscaler
        self._ledger = ledger
        self._mockups = mockups
        self._options = options or PrintOptions()

    async def __call__(self, image: bytes, profile_id: str, *, name: str = "design") -> PrintJob:
        """Raises `KeyError` for an unknown profile and `BudgetExceededError` (before any paid
        call) when the estimated post-process cost does not fit today's remaining budget.
        Paid steps without a port are skipped with a warning; a mockup failure never loses the
        already-paid print file (it is reported in `PrintJob.warnings`)."""
        profile = self._profiles.get(profile_id)
        self._check_budget(image, profile)
        result = await prepare_for_print(
            image,
            profile,
            background_remover=self._background_remover,
            upscaler=self._upscaler,
            ledger=self._ledger,
            options=self._options,
        )
        file_ref = self._storage.save(
            result.data, name=f"{name}-{profile.id}-print", media_type=result.media_type
        )
        warnings: list[str] = []
        try:
            previews = await self._render_mockups(result.data, profile)
        except Exception as exc:  # mockups are a preview; the print file is what was paid for
            previews = []
            warnings.append(f"mockup preview failed: {exc}")
        return PrintJob(print_result=result, file_ref=file_ref, mockups=previews, warnings=warnings)

    def _check_budget(self, image: bytes, profile: OutputProfile) -> None:
        if self._ledger is None:
            return
        with Image.open(io.BytesIO(image)) as source:
            size = source.size
        estimate = estimate_post_process_cost(
            size,
            profile,
            background_remover=self._background_remover,
            upscaler=self._upscaler,
            options=self._options,
        )
        remaining = self._ledger.remaining_today()
        if estimate > remaining:
            raise BudgetExceededError(estimate, remaining)

    async def _render_mockups(self, data: bytes, profile: OutputProfile) -> list[MockupPreview]:
        if not profile.mockup:
            return []
        catalog = self._mockups or await asyncio.to_thread(load_mockup_catalog)
        return [
            MockupPreview(s.id, s.name, await asyncio.to_thread(render_mockup, data, s.id, catalog=catalog))
            for s in catalog.by_kind(profile.mockup)
        ]
