"""Use case: send one prompt to 1-N models x K variants in parallel.

Each variant is an independent call (n=1) so failures stay granular: transient errors
(`ProviderError.retryable`, per-call timeouts) are retried with exponential backoff and any
remaining failure is reported next to the successful variants instead of aborting the batch.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lookpress.core.domain import Design, Variant
from lookpress.core.domain.generation import GeneratedImage, GenerationRequest, ProviderError
from lookpress.core.ports import CostLedger, GenerationRepository, ImageGenerator

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class ModelSelection:
    provider: str
    model_id: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VariantsRequest:
    prompt: str
    models: Sequence[ModelSelection]
    variants_per_model: int = 1
    aspect_ratio: str | None = "1:1"
    profile_id: str | None = None
    template_id: str | None = None

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if not self.models:
            raise ValueError("select at least one model")
        if self.variants_per_model < 1:
            raise ValueError("variants_per_model must be >= 1")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 1.0
    max_delay_s: float = 10.0
    timeout_s: float = 180.0

    def delay_before_retry(self, failed_attempt: int) -> float:
        return min(self.max_delay_s, self.base_delay_s * 2 ** (failed_attempt - 1))


@dataclass(frozen=True)
class CostEstimate:
    total_usd: float
    unpriced: list[ModelSelection]


@dataclass(frozen=True)
class VariantError:
    provider: str
    model_id: str
    message: str
    retryable: bool
    attempts: int
    status_code: int | None = None


class BudgetExceededError(Exception):
    """The estimated cost of a request does not fit in what is left of today's budget."""

    def __init__(self, estimate_usd: float, remaining_usd: float) -> None:
        super().__init__(
            f"estimated cost ${estimate_usd:.2f} exceeds the ${max(remaining_usd, 0.0):.2f} left "
            "in today's daily budget; reduce models/variants or raise DAILY_BUDGET_USD"
        )
        self.estimate_usd = estimate_usd
        self.remaining_usd = remaining_usd


@dataclass(frozen=True)
class GenerationResult:
    design: Design
    errors: list[VariantError]
    estimate: CostEstimate

    @property
    def actual_cost_usd(self) -> float:
        return self.design.total_cost_usd


class GenerateVariants:
    def __init__(
        self,
        generators: Mapping[str, ImageGenerator],
        *,
        retry: RetryPolicy | None = None,
        sleep: Sleep = asyncio.sleep,
        ledger: CostLedger | None = None,
        repository: GenerationRepository | None = None,
    ) -> None:
        self._generators = generators
        self._ledger = ledger
        self._repository = repository
        self._retry = retry or RetryPolicy()
        self._sleep = sleep

    def estimate(self, request: VariantsRequest) -> CostEstimate:
        total, unpriced = 0.0, []
        for selection in request.models:
            generator = self._generators.get(selection.provider)
            cost = (
                generator.estimate_cost(selection.model_id, request.variants_per_model) if generator else None
            )
            if cost is None:
                unpriced.append(selection)
            else:
                total += cost
        return CostEstimate(total_usd=total, unpriced=unpriced)

    async def __call__(self, request: VariantsRequest) -> GenerationResult:
        """Generate all variants. Raises `BudgetExceededError` before any call when a ledger
        is configured and the priced estimate exceeds today's remaining budget (unpriced
        models cannot be checked and are listed in `estimate.unpriced`). With a `repository`, a
        design with at least one variant is saved to history."""
        estimate = self.estimate(request)
        if self._ledger is not None:
            remaining = self._ledger.remaining_today()
            if estimate.total_usd > remaining:
                raise BudgetExceededError(estimate.total_usd, remaining)
        jobs = [
            self._generate_one(request, selection)
            for selection in request.models
            for _ in range(request.variants_per_model)
        ]
        outcomes = await asyncio.gather(*jobs)

        variants = [o for o in outcomes if isinstance(o, Variant)]
        errors = [o for o in outcomes if isinstance(o, VariantError)]
        self._charge(variants)
        design = Design(
            prompt=request.prompt,
            profile_id=request.profile_id,
            template_id=request.template_id,
            variants=variants,
        )
        if self._repository is not None and variants:
            self._repository.save(design)
        return GenerationResult(design=design, errors=errors, estimate=estimate)

    def _charge(self, variants: list[Variant]) -> None:
        if self._ledger is None:
            return
        for variant in variants:
            cost = variant.cost_usd
            if cost is None:
                generator = self._generators.get(variant.provider)
                cost = generator.estimate_cost(variant.model_id, 1) if generator else None
            if cost is not None:
                self._ledger.record(provider=variant.provider, model_id=variant.model_id, cost_usd=cost)

    async def _generate_one(
        self, request: VariantsRequest, selection: ModelSelection
    ) -> Variant | VariantError:
        generator = self._generators.get(selection.provider)
        if generator is None:
            return VariantError(
                selection.provider, selection.model_id, "provider not configured", retryable=False, attempts=0
            )
        call = GenerationRequest(
            prompt=request.prompt,
            model_id=selection.model_id,
            n=1,
            aspect_ratio=request.aspect_ratio,
            params=selection.params,
        )
        attempt = 0
        while True:
            attempt += 1
            try:
                images = await asyncio.wait_for(generator.generate(call), self._retry.timeout_s)
                return _to_variant(images[0])
            except TimeoutError:
                error = _error(selection, f"timeout after {self._retry.timeout_s}s", True, attempt)
            except ProviderError as exc:
                error = _error(selection, exc.message, exc.retryable, attempt, exc.status_code)
            except Exception as exc:  # an adapter bug must not sink the whole batch
                error = _error(selection, f"{type(exc).__name__}: {exc}", False, attempt)
            if not error.retryable or attempt >= self._retry.max_attempts:
                return error
            await self._sleep(self._retry.delay_before_retry(attempt))


def _error(
    selection: ModelSelection, message: str, retryable: bool, attempts: int, status: int | None = None
) -> VariantError:
    return VariantError(
        provider=selection.provider,
        model_id=selection.model_id,
        message=message,
        retryable=retryable,
        attempts=attempts,
        status_code=status,
    )


def _to_variant(image: GeneratedImage) -> Variant:
    return Variant(
        model_id=image.model_id,
        provider=image.provider,
        image_bytes=image.data,
        media_type=image.media_type,
        cost_usd=image.cost_usd,
        latency_s=image.latency_s,
    )
