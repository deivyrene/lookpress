"""Use case: one marketing image from real product photos and a rendered preset instruction.

The preset (`web_media.marketing_presets`) writes the instruction; this use case only guards the
daily budget, calls the multi-image editor and records the spend. The result still needs a human
look, and for small-text prints the local `web_media.print_composite` step.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from lookpress.core.application.generate_variants import BudgetExceededError
from lookpress.core.domain.generation import GeneratedImage
from lookpress.core.ports import CostLedger, ReferenceImageEditor


@dataclass(frozen=True)
class MarketingShotRequest:
    instruction: str
    images: Sequence[tuple[bytes, str]]  # (data, media type); image 1 is the main garment
    aspect_ratio: str | None = None
    resolution: str | None = None
    model_id: str | None = None


class MarketingShot:
    def __init__(self, editor: ReferenceImageEditor, *, ledger: CostLedger | None = None) -> None:
        self._editor = editor
        self._ledger = ledger

    async def run(self, request: MarketingShotRequest) -> GeneratedImage:
        """Raises `BudgetExceededError` before calling when the estimate does not fit today's budget,
        and `ProviderError` when the editor fails."""
        model = request.model_id or self._editor.default_model
        estimate = self._editor.estimate_cost(model, 1)
        if self._ledger is not None and estimate is not None:
            remaining = self._ledger.remaining_today()
            if estimate > remaining:
                raise BudgetExceededError(estimate, remaining)

        image = await self._editor.edit_references(
            request.images,
            request.instruction,
            model_id=request.model_id,
            aspect_ratio=request.aspect_ratio,
            resolution=request.resolution,
        )
        cost = image.cost_usd if image.cost_usd is not None else estimate
        if self._ledger is not None and cost is not None:
            self._ledger.record(provider=image.provider, model_id=image.model_id, cost_usd=cost)
        return image
