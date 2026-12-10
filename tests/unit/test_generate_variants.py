import asyncio
from collections.abc import Callable

import pytest

from lookpress.core.application.generate_variants import (
    BudgetExceededError,
    GenerateVariants,
    ModelSelection,
    RetryPolicy,
    VariantsRequest,
)
from lookpress.core.domain.generation import (
    GeneratedImage,
    GenerationRequest,
    ModelInfo,
    ProviderError,
)


class FakeGenerator:
    """Scripted ImageGenerator: `script` returns an image or raises, per call."""

    def __init__(
        self,
        provider: str,
        price: float | None = 0.05,
        cost: float | None = 0.05,
        script: Callable[[int], None] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.provider = provider
        self.price = price
        self.cost = cost
        self.script = script
        self.delay = delay
        self.calls: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        self.calls.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.script:
            self.script(len(self.calls))
        return [
            GeneratedImage(
                data=b"img",
                media_type="image/png",
                provider=self.provider,
                model_id=request.model_id,
                cost_usd=self.cost,
                latency_s=0.1,
            )
            for _ in range(request.n)
        ]

    async def list_models(self) -> list[ModelInfo]:
        return []

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return None if self.price is None else self.price * n


def _fail_on(*calls: int, retryable: bool = True, status: int = 503) -> Callable[[int], None]:
    def script(call: int) -> None:
        if call in calls:
            raise ProviderError("p", "m", "boom", retryable=retryable, status_code=status)

    return script


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


FAST = RetryPolicy(max_attempts=3, base_delay_s=1.0, max_delay_s=10.0, timeout_s=5.0)


def _use_case(generators: dict, retry: RetryPolicy = FAST, sleep=None) -> GenerateVariants:
    return GenerateVariants(generators, retry=retry, sleep=sleep or SleepRecorder())


def _request(*selections: ModelSelection, k: int = 2, **kw: object) -> VariantsRequest:
    return VariantsRequest(prompt="a fox", models=list(selections), variants_per_model=k, **kw)


async def test_fans_out_models_times_variants_with_one_image_per_call() -> None:
    a, b = FakeGenerator("openrouter"), FakeGenerator("xai")
    request = _request(ModelSelection("openrouter", "m1"), ModelSelection("xai", "m2"), k=3)

    result = await _use_case({"openrouter": a, "xai": b})(request)

    assert len(result.design.variants) == 6
    assert len(a.calls) == len(b.calls) == 3
    assert all(c.n == 1 and c.prompt == "a fox" for c in a.calls + b.calls)
    assert result.errors == []
    assert {v.model_id for v in result.design.variants} == {"m1", "m2"}
    assert result.design.prompt == "a fox"


async def test_calls_run_in_parallel() -> None:
    gen = FakeGenerator("openrouter", delay=0.2)
    request = _request(ModelSelection("openrouter", "m1"), ModelSelection("openrouter", "m2"), k=3)

    start = asyncio.get_running_loop().time()
    await _use_case({"openrouter": gen})(request)

    assert asyncio.get_running_loop().time() - start < 0.5


async def test_passes_aspect_ratio_and_model_params() -> None:
    gen = FakeGenerator("openrouter")
    request = _request(ModelSelection("openrouter", "m1", {"quality": "high"}), k=1, aspect_ratio="4:5")

    await _use_case({"openrouter": gen})(request)

    assert gen.calls[0].aspect_ratio == "4:5"
    assert gen.calls[0].params == {"quality": "high"}


def test_estimate_sums_known_prices_and_lists_unpriced_models() -> None:
    use_case = _use_case(
        {"openrouter": FakeGenerator("openrouter", price=0.05), "xai": FakeGenerator("xai", price=None)}
    )

    estimate = use_case.estimate(
        _request(ModelSelection("openrouter", "m1"), ModelSelection("xai", "m2"), k=2)
    )

    assert estimate.total_usd == pytest.approx(0.10)
    assert estimate.unpriced == [ModelSelection("xai", "m2")]


async def test_result_carries_estimate_and_actual_cost() -> None:
    gen = FakeGenerator("openrouter", price=0.05, cost=0.06)

    result = await _use_case({"openrouter": gen})(_request(ModelSelection("openrouter", "m1"), k=2))

    assert result.estimate.total_usd == pytest.approx(0.10)
    assert result.actual_cost_usd == pytest.approx(0.12)
    assert all(v.cost_usd == pytest.approx(0.06) for v in result.design.variants)


async def test_retries_retryable_errors_with_exponential_backoff() -> None:
    sleep = SleepRecorder()
    gen = FakeGenerator("openrouter", script=_fail_on(1, 2))

    result = await _use_case({"openrouter": gen}, sleep=sleep)(
        _request(ModelSelection("openrouter", "m1"), k=1)
    )

    assert len(result.design.variants) == 1
    assert len(gen.calls) == 3
    assert sleep.delays == [1.0, 2.0]


async def test_backoff_is_capped() -> None:
    sleep = SleepRecorder()
    policy = RetryPolicy(max_attempts=4, base_delay_s=4.0, max_delay_s=5.0, timeout_s=5.0)
    gen = FakeGenerator("openrouter", script=_fail_on(1, 2, 3))

    await _use_case({"openrouter": gen}, retry=policy, sleep=sleep)(
        _request(ModelSelection("openrouter", "m1"), k=1)
    )

    assert sleep.delays == [4.0, 5.0, 5.0]


async def test_non_retryable_errors_fail_fast() -> None:
    gen = FakeGenerator("openrouter", script=_fail_on(1, retryable=False, status=400))

    result = await _use_case({"openrouter": gen})(_request(ModelSelection("openrouter", "m1"), k=1))

    assert len(gen.calls) == 1
    [error] = result.errors
    assert error.provider == "openrouter"
    assert error.model_id == "m1"
    assert error.retryable is False
    assert error.status_code == 400
    assert error.attempts == 1


async def test_partial_failure_returns_successes_and_structured_errors() -> None:
    ok = FakeGenerator("openrouter", cost=0.05)
    broken = FakeGenerator("xai", script=_fail_on(*range(1, 10)))
    request = _request(ModelSelection("openrouter", "m1"), ModelSelection("xai", "m2"), k=2)

    result = await _use_case({"openrouter": ok, "xai": broken})(request)

    assert len(result.design.variants) == 2
    assert len(result.errors) == 2
    assert all(e.provider == "xai" and e.attempts == 3 and e.retryable for e in result.errors)
    assert result.actual_cost_usd == pytest.approx(0.10)


async def test_per_call_timeout_is_retried_then_reported() -> None:
    slow = FakeGenerator("openrouter", delay=1.0)
    policy = RetryPolicy(max_attempts=2, base_delay_s=0.0, max_delay_s=0.0, timeout_s=0.05)

    result = await _use_case({"openrouter": slow}, retry=policy)(
        _request(ModelSelection("openrouter", "m1"), k=1)
    )

    assert len(slow.calls) == 2
    [error] = result.errors
    assert "timeout" in error.message
    assert error.retryable is True


async def test_unknown_provider_is_reported_not_raised() -> None:
    result = await _use_case({})(_request(ModelSelection("ghost", "m"), k=2))

    assert result.design.variants == []
    assert len(result.errors) == 2
    assert result.errors[0].provider == "ghost"


async def test_unexpected_exceptions_become_non_retryable_errors() -> None:
    def explode(_: int) -> None:
        raise RuntimeError("bug")

    gen = FakeGenerator("openrouter", script=explode)

    result = await _use_case({"openrouter": gen})(_request(ModelSelection("openrouter", "m1"), k=1))

    assert len(gen.calls) == 1
    assert result.errors[0].retryable is False
    assert "RuntimeError" in result.errors[0].message


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prompt": " ", "models": [ModelSelection("p", "m")]},
        {"prompt": "x", "models": []},
        {"prompt": "x", "models": [ModelSelection("p", "m")], "variants_per_model": 0},
    ],
)
def test_request_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        VariantsRequest(**kwargs)


class FakeLedger:
    def __init__(self, remaining: float) -> None:
        self.remaining = remaining
        self.entries: list[tuple[str, str, float]] = []

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        self.entries.append((provider, model_id, cost_usd))
        self.remaining -= cost_usd

    def spent_on(self, day) -> float:
        return sum(e[2] for e in self.entries)

    def remaining_today(self) -> float:
        return self.remaining


async def test_refuses_when_estimate_exceeds_remaining_daily_budget() -> None:
    gen = FakeGenerator("openrouter", price=0.05)
    ledger = FakeLedger(remaining=0.09)
    use_case = GenerateVariants({"openrouter": gen}, retry=FAST, sleep=SleepRecorder(), ledger=ledger)

    with pytest.raises(BudgetExceededError) as exc:
        await use_case(_request(ModelSelection("openrouter", "m1"), k=2))

    assert exc.value.estimate_usd == pytest.approx(0.10)
    assert exc.value.remaining_usd == pytest.approx(0.09)
    assert "daily budget" in str(exc.value)
    assert gen.calls == []
    assert ledger.entries == []


async def test_records_actual_cost_of_each_variant_after_generation() -> None:
    gen = FakeGenerator("openrouter", price=0.05, cost=0.06)
    ledger = FakeLedger(remaining=1.0)
    use_case = GenerateVariants({"openrouter": gen}, retry=FAST, sleep=SleepRecorder(), ledger=ledger)

    await use_case(_request(ModelSelection("openrouter", "m1"), k=2))

    assert ledger.entries == [("openrouter", "m1", 0.06), ("openrouter", "m1", 0.06)]


async def test_unreported_cost_falls_back_to_price_estimate_in_ledger() -> None:
    gen = FakeGenerator("stability", price=0.03, cost=None)
    ledger = FakeLedger(remaining=1.0)
    use_case = GenerateVariants({"stability": gen}, retry=FAST, sleep=SleepRecorder(), ledger=ledger)

    await use_case(_request(ModelSelection("stability", "core"), k=1))

    assert ledger.entries == [("stability", "core", pytest.approx(0.03))]


async def test_failed_variants_are_not_charged() -> None:
    gen = FakeGenerator("openrouter", cost=0.06, script=_fail_on(1, retryable=False))
    ledger = FakeLedger(remaining=1.0)
    use_case = GenerateVariants({"openrouter": gen}, retry=FAST, sleep=SleepRecorder(), ledger=ledger)

    await use_case(_request(ModelSelection("openrouter", "m1"), k=2))

    assert len(ledger.entries) == 1


class FakeRepository:
    def __init__(self) -> None:
        self.saved: list = []

    def save(self, design) -> None:
        self.saved.append(design)

    def get(self, design_id: str):
        return next((d for d in self.saved if d.id == design_id), None)

    def list_recent(self, limit: int = 50) -> list:
        return self.saved[-limit:]


async def test_saves_the_design_to_history_when_a_repository_is_given() -> None:
    repo = FakeRepository()
    use_case = GenerateVariants(
        {"openrouter": FakeGenerator("openrouter")}, retry=FAST, sleep=SleepRecorder(), repository=repo
    )

    result = await use_case(_request(ModelSelection("openrouter", "m1"), k=2, profile_id="dtf"))

    assert repo.saved == [result.design]
    assert result.design.profile_id == "dtf"


async def test_does_not_save_a_design_without_any_variant() -> None:
    repo = FakeRepository()
    gen = FakeGenerator("openrouter", script=_fail_on(1, retryable=False))
    use_case = GenerateVariants({"openrouter": gen}, retry=FAST, sleep=SleepRecorder(), repository=repo)

    result = await use_case(_request(ModelSelection("openrouter", "m1"), k=1))

    assert result.errors
    assert repo.saved == []
