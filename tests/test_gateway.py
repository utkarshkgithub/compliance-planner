"""Gateway behaviour with fake providers: retries, fallback, budgets, rate limits, concurrency."""

import asyncio

import pytest

from compliance_planner.llm import LLMProviderError, LLMRateLimited, LLMRequestError, LLMResponse, LLMTimeout, ModelConfig
from compliance_planner.llm.budget import RequestCapExceeded, BudgetExceeded, CostMeter, RequestBudget
from compliance_planner.llm.gateway import Gateway, NoModelAvailable, RetryPolicy
from compliance_planner.llm.rate_limiter import SlidingWindowLimiter


def _cfg(mid: str, price: float = 1.0, rpm: int = 1000, tpm: int = 10_000_000, key_env: str = "") -> ModelConfig:
    return ModelConfig(mid, "openai", "http://x/v1", key_env, mid, price, price, rpm, tpm)


class FakeClient:
    """Scripted provider: per model a list of outcomes ("ok" or an exception instance)."""

    def __init__(self, script: dict[str, list]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []
        self.template_tokens = 8

    async def complete(self, cfg, system, user, max_tokens=2048):
        self.calls.append(cfg.id)
        outcome = self.script[cfg.id].pop(0) if self.script.get(cfg.id) else "ok"
        await asyncio.sleep(0)
        if outcome != "ok":
            raise outcome
        n_in = (len(system) + len(user)) // 4 + self.template_tokens
        return LLMResponse("{}", n_in, 50, cfg.id, cfg.cost_usd(n_in, 50), 1)


async def _no_sleep(_s: float) -> None:
    return None


def _gw(models, chain, script, meter=None, retries=2):
    client = FakeClient(script)
    gw = Gateway({m.id: m for m in models}, {"plan": chain}, client, meter, RetryPolicy(max_retries=retries), sleep=_no_sleep, jitter=lambda: 0.0)
    return gw, client


def _run(gw, budget=None):
    return asyncio.run(gw.complete("plan", "sys", "user", 100, budget or RequestBudget(cap_usd=1.0)))


def test_transient_failures_are_retried_on_the_same_model() -> None:
    gw, client = _gw([_cfg("a")], ["a"], {"a": [LLMProviderError("500"), LLMTimeout("t"), "ok"]})
    assert _run(gw).model_id == "a"
    assert client.calls == ["a", "a", "a"]


def test_falls_back_when_a_model_keeps_failing() -> None:
    gw, client = _gw([_cfg("a"), _cfg("b")], ["a", "b"], {"a": [LLMProviderError("down")] * 3, "b": ["ok"]})
    budget = RequestBudget(cap_usd=1.0)
    assert _run(gw, budget).model_id == "b"
    assert client.calls == ["a", "a", "a", "b"]
    assert budget.calls == [("plan", "b")]


def test_request_rejection_is_not_retried_but_falls_back() -> None:
    gw, client = _gw([_cfg("a"), _cfg("b")], ["a", "b"], {"a": [LLMRequestError("400")], "b": ["ok"]})
    assert _run(gw).model_id == "b"
    assert client.calls == ["a", "b"]


def test_a_hung_model_falls_back_at_once_instead_of_being_retried() -> None:
    gw, client = _gw([_cfg("a"), _cfg("b")], ["a", "b"], {"a": [LLMTimeout("t")] * 3, "b": ["ok"]})
    assert _run(gw).model_id == "b"
    assert client.calls == ["a", "b"]


def test_with_default_settings_a_hanging_model_leaves_the_backup_time_to_answer() -> None:
    """Default deadline (300 s) and model timeouts (180-300 s): before, the hung model used the whole
    deadline across its retries and the backup was never called."""
    import time

    class Clock:
        now = 1000.0

    class HangingClient(FakeClient):
        timeouts: list[float] = []

        async def complete(self, cfg, system, user, max_tokens=2048):
            if cfg.id == "hangs":
                self.calls.append(cfg.id)
                self.timeouts.append(cfg.timeout_s)
                Clock.now += cfg.timeout_s  # the HTTP client gives up after timeout_s
                raise LLMTimeout(f"{cfg.id}: timed out after {cfg.timeout_s}s")
            Clock.now += 60  # a normal, slow answer
            return await super().complete(cfg, system, user, max_tokens)

    hangs = ModelConfig("hangs", "openai", "http://x/v1", "", "hangs", 1.0, 1.0, 1000, 10_000_000, timeout_s=300)
    backup = ModelConfig("backup", "openai", "http://x/v1", "", "backup", 1.0, 1.0, 1000, 10_000_000, timeout_s=300)
    client = HangingClient({})
    gw = Gateway({"hangs": hangs, "backup": backup}, {"plan": ["hangs", "backup"]}, client, None, RetryPolicy(max_retries=2), sleep=_no_sleep, jitter=lambda: 0.0)
    real = time.monotonic
    time.monotonic = lambda: Clock.now
    try:
        resp = _run(gw, RequestBudget(cap_usd=1.0, deadline=Clock.now + 300))
    finally:
        time.monotonic = real
    assert resp.model_id == "backup"
    assert client.calls == ["hangs", "backup"]
    assert client.timeouts == [150.0]  # half of the 300 s left; the backup then has 150 s


def test_the_backup_of_a_hung_model_gets_all_the_time_left_not_half_again() -> None:
    import time

    seen: dict[str, float] = {}

    class Recording(FakeClient):
        async def complete(self, cfg, system, user, max_tokens=2048):
            seen[cfg.id] = cfg.timeout_s
            return await super().complete(cfg, system, user, max_tokens)

    models = [ModelConfig(m, "openai", "http://x/v1", "", m, 1.0, 1.0, 1000, 10_000_000, timeout_s=300) for m in "abc"]
    client = Recording({"a": [LLMTimeout("t")]})
    gw = Gateway({m.id: m for m in models}, {"plan": ["a", "b", "c"]}, client, None, RetryPolicy(max_retries=2), sleep=_no_sleep, jitter=lambda: 0.0)
    assert _run(gw, RequestBudget(cap_usd=1.0, deadline=time.monotonic() + 200)).model_id == "b"
    assert 99 < seen["a"] <= 100 and 199 < seen["b"] <= 200


def test_all_models_failing_raises_the_last_typed_error() -> None:
    gw, _ = _gw([_cfg("a"), _cfg("b")], ["a", "b"], {"a": [LLMTimeout("t")] * 3, "b": [LLMTimeout("t")] * 3})
    with pytest.raises(LLMTimeout):
        _run(gw)


def test_retry_after_is_respected() -> None:
    delays: list[float] = []

    async def record(s: float) -> None:
        delays.append(s)

    client = FakeClient({"a": [LLMRateLimited("429", retry_after=7.0), "ok"]})
    gw = Gateway({"a": _cfg("a")}, {"plan": ["a"]}, client, policy=RetryPolicy(max_retries=2), sleep=record, jitter=lambda: 0.0)
    _run(gw)
    assert delays == [7.0]


def test_models_without_their_api_key_are_skipped(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_KEY", raising=False)
    gw, client = _gw([_cfg("a", key_env="MISSING_KEY"), _cfg("b")], ["a", "b"], {"b": ["ok"]})
    assert _run(gw).model_id == "b" and client.calls == ["b"]
    gw2, _ = _gw([_cfg("a", key_env="MISSING_KEY")], ["a"], {})
    with pytest.raises(NoModelAvailable, match="MISSING_KEY"):
        _run(gw2)


def test_budget_is_checked_before_the_call_and_never_retried() -> None:
    gw, client = _gw([_cfg("a", price=1000.0)], ["a"], {"a": ["ok"]})
    with pytest.raises(RequestCapExceeded, match=r"cost cap \(\$0\.0100\) is too low") as info:
        _run(gw, RequestBudget(cap_usd=0.01))
    assert client.calls == []  # refused before spending anything
    assert "DEFAULT_MAX_COST_USD" in str(info.value) and "PER_REQUEST_CAP_USD" in str(info.value)  # says what to raise


def test_parallel_load_never_overspends_and_totals_are_exact() -> None:
    meter = CostMeter(total_budget_usd=3.0)
    gw, client = _gw([_cfg("a", price=1000.0)], ["a"], {"a": []}, meter=meter)
    prompt = "x" * 400  # ~100 tokens real, reserved as ~150 + 100 output

    async def go():
        budgets = [RequestBudget(cap_usd=10.0) for _ in range(50)]
        results = await asyncio.gather(*(gw.complete("plan", "s", prompt, 100, b) for b in budgets), return_exceptions=True)
        return budgets, results

    budgets, results = asyncio.run(go())
    ok = [r for r in results if not isinstance(r, Exception)]
    refused = [r for r in results if isinstance(r, BudgetExceeded)]
    assert len(ok) + len(refused) == 50 and ok and refused  # the budget really was the constraint
    assert meter.spent_usd <= meter.total_budget_usd
    assert gw.overruns == 0
    assert meter.reserved_usd == pytest.approx(0.0)
    assert meter.spent_usd == pytest.approx(sum(b.spent_usd for b in budgets))
    assert meter.spent_usd == pytest.approx(sum(r.cost_usd for r in ok))
    assert meter.input_tokens == sum(r.input_tokens for r in ok) and len(client.calls) == len(ok)


def test_hidden_template_tokens_are_learned_so_later_calls_reserve_enough() -> None:
    gw, client = _gw([_cfg("a", price=1000.0)], ["a"], {"a": []})
    client.template_tokens = 400  # provider adds far more tokens than the prompt text suggests
    budget = RequestBudget(cap_usd=100.0)
    asyncio.run(gw.complete("plan", "s", "u", 100, budget))
    assert gw.overruns == 1  # first call: estimate could not know
    for _ in range(3):
        asyncio.run(gw.complete("plan", "s", "u", 100, budget))
    assert gw.overruns == 1  # corrected from then on


def test_request_limit_holds_in_every_60_second_window() -> None:
    now = [0.0]

    async def fake_sleep(s: float) -> None:
        now[0] += s

    limiter = SlidingWindowLimiter(60, clock=lambda: now[0], sleep=fake_sleep)
    stamps: list[float] = []

    async def go():
        for _ in range(100):
            await limiter.take(1)
            stamps.append(now[0])

    asyncio.run(go())
    for t in stamps:
        assert len([s for s in stamps if t - 60 < s <= t]) <= 60
    assert stamps[-1] >= 60.0  # the 61st request had to wait for the first to leave the window


def test_token_estimate_is_replaced_by_actual_use() -> None:
    limiter = SlidingWindowLimiter(1000, clock=lambda: 0.0)

    async def go():
        entry = await limiter.take(900)
        limiter.adjust(entry, 100)
        await limiter.take(800)  # fits only because the 900 estimate was corrected to 100

    asyncio.run(go())
    assert limiter.used() == 900


def test_calls_waiting_for_tokens_do_not_burst_past_the_request_limit() -> None:
    """Regression from the parallel load test, replayed 200x faster: 25 requests x 3 steps x 3
    timed-out attempts, rpm 30, tpm 200k. Taking request slots before waiting for tokens let 55
    calls start inside one window; admitting both together keeps it at 30."""
    from compliance_planner.llm.rate_limiter import ModelLimiter

    window = 60 / 200
    limiter = ModelLimiter(30, 200_000, window_s=window)
    starts: list[float] = []

    async def attempt(estimated_tokens: int) -> None:
        entry = await limiter.acquire(estimated_tokens)
        starts.append(entry.at)  # the limiter's admission time (not affected by event-loop delays)
        await asyncio.sleep(5 / 200)  # the call times out after 5 s
        limiter.settle(entry, 0)

    async def request() -> None:
        for estimate in (1_100, 16_000, 3_500):  # decompose, plan, verify
            for _ in range(3):
                await attempt(estimate)

    async def go():
        await asyncio.gather(*(request() for _ in range(25)))

    asyncio.run(go())
    assert len(starts) == 225
    assert max(len([s for s in starts if t - window < s <= t]) for t in starts) <= 30


# ---- fallback on rate limit (guide 4.3 / FR-13) ---------------------------------------------------
def test_calls_beyond_the_primary_rate_limit_go_to_the_fallback() -> None:
    """Primary allows 2 requests a minute; 10 parallel calls: 2 on the primary, 8 on the fallback, no waiting."""
    gw, client = _gw([_cfg("a", rpm=2), _cfg("b")], ["a", "b"], {})

    async def go():
        return await asyncio.gather(*(gw.complete("plan", "s", "u", 100, RequestBudget(cap_usd=1.0)) for _ in range(10)))

    results = asyncio.run(go())
    assert [r.model_id for r in results].count("a") == 2
    assert [r.model_id for r in results].count("b") == 8
    assert gw.diverted["a"] == 8


def test_short_waits_stay_on_the_primary() -> None:
    """If the primary frees up within rate_limit_max_wait_s, the call waits for it instead of falling back."""
    gw, client = _gw([_cfg("a", rpm=1), _cfg("b")], ["a", "b"], {})
    gw.policy = RetryPolicy(rate_limit_max_wait_s=120.0)
    budget = RequestBudget(cap_usd=1.0)
    limiter = gw.limiters["a"]
    assert limiter.estimated_wait(100) == 0
    asyncio.run(gw.complete("plan", "s", "u", 100, budget))
    assert 0 < limiter.estimated_wait(100) <= 60  # next slot within the minute, so it would wait
    assert gw.diverted["a"] == 0 and client.calls == ["a"]


def test_every_model_at_its_limit_past_the_deadline_fails_fast_with_429() -> None:
    import time

    from compliance_planner.llm.gateway import AllModelsRateLimited

    gw, client = _gw([_cfg("a", rpm=1), _cfg("b", rpm=1)], ["a", "b"], {})
    for _ in range(2):  # use up both models' minute
        asyncio.run(gw.complete("plan", "s", "u", 100, RequestBudget(cap_usd=1.0)))
    started = time.monotonic()
    with pytest.raises(AllModelsRateLimited) as info:
        asyncio.run(gw.complete("plan", "s", "u", 100, RequestBudget(cap_usd=1.0, deadline=time.monotonic() + 2)))
    assert time.monotonic() - started < 1  # refused up front, not after waiting
    assert isinstance(info.value, LLMRateLimited) and info.value.retry_after > 2
    assert len(client.calls) == 2  # no provider call was made
    assert gw.meter.reserved_usd == pytest.approx(0.0)


def test_past_the_deadline_is_a_timeout_not_a_rate_limit() -> None:
    import time

    gw, client = _gw([_cfg("a")], ["a"], {})
    with pytest.raises(LLMTimeout, match="deadline"):
        _run(gw, RequestBudget(cap_usd=1.0, deadline=time.monotonic() - 1))
    assert client.calls == []


def test_a_timed_out_call_is_charged_its_input_so_the_fallback_fits_under_the_cap() -> None:
    meter = CostMeter()
    big = _cfg("a", price=10.0)
    gw, client = _gw([big, _cfg("b", price=10.0)], ["a", "b"], {"a": [LLMTimeout("t")], "b": ["ok"]}, meter=meter)
    budget = RequestBudget(cap_usd=0.0020)  # one worst-case reservation ($0.0013) plus an input charge, not two reservations
    assert asyncio.run(gw.complete("plan", "sys", "user", 100, budget)).model_id == "b"
    assert client.calls == ["a", "b"]
    hung_charge = meter.spent_usd - budget.cost_by_step["plan"]
    assert 0 < hung_charge < 0.0005  # its input only, not its $0.0013 worst case


def test_a_call_that_times_out_is_charged_its_reservation() -> None:
    meter = CostMeter()
    gw, _ = _gw([_cfg("a")], ["a"], {"a": [LLMTimeout("t"), LLMProviderError("500")]}, meter=meter, retries=2)
    budget = RequestBudget(cap_usd=1.0)
    resp = _run(gw, budget)
    assert meter.spent_usd > resp.cost_usd


def test_a_call_started_just_before_the_deadline_gets_at_most_one_second() -> None:
    import time

    seen: list[float] = []

    class Recording(FakeClient):
        async def complete(self, cfg, system, user, max_tokens=2048):
            seen.append(cfg.timeout_s)
            return await super().complete(cfg, system, user, max_tokens)

    model = ModelConfig("a", "openai", "http://x/v1", "", "a", 1.0, 1.0, 1000, 10_000_000, timeout_s=300)
    gw = Gateway({"a": model}, {"plan": ["a"]}, Recording({}), None, RetryPolicy(max_retries=0), sleep=_no_sleep, jitter=lambda: 0.0)
    _run(gw, RequestBudget(cap_usd=1.0, deadline=time.monotonic() + 0.3))
    assert seen == [1.0]  # never the model's own 300 s
