"""The one door every model call goes through.

For a pipeline step it walks the step's model chain (chosen model first, then fallbacks) and for
each attempt: reserve the worst-case cost against the request cap and the total budget -> wait
for the model's rate limits -> call -> settle the real cost. Retryable failures (429, 5xx,
timeouts, connection errors, malformed bodies) are retried with exponential backoff and jitter,
honouring Retry-After; when a model keeps failing, the next model in the chain is tried. A 4xx
rejection is not retried on the same model (it will not get better) but still falls back. A model
that hangs is not retried either when a fallback exists, and the first model of such a chain may use
at most half of the request's remaining time, so a hung model always leaves its backup time to
answer. Budget errors are never retried or bypassed. Models whose API key is not set are skipped.
"""

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, replace
import os
import random
import time

from compliance_planner.llm.budget import CostMeter, RequestBudget
from compliance_planner.llm.client import (
    LLMClient,
    LLMError,
    LLMProviderError,
    LLMRateLimited,
    LLMRequestError,
    LLMResponse,
    LLMResponseError,
    LLMTimeout,
)
from compliance_planner.llm.config import ModelConfig

log = logging.getLogger(__name__)
from compliance_planner.llm.rate_limiter import ModelLimiter

RETRYABLE = (LLMRateLimited, LLMProviderError, LLMTimeout, LLMResponseError)
CHARS_PER_TOKEN_WORST_CASE = 3.0  # English prose is ~4 chars/token; 3 keeps the reservation an over-estimate


class NoModelAvailable(LLMRequestError):
    """No model in the step's chain is usable (e.g. none of their API keys is set)."""


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN_WORST_CASE) + 16


@dataclass(frozen=True)
class CallRecord:
    """One attempt at a model call, kept for load tests and diagnostics."""

    step: str
    model_id: str
    started: float  # monotonic seconds
    outcome: str  # "ok" or the error class name
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2  # per model, after the first attempt
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    # A model whose own rate limit would make the call wait longer than this is passed over for the
    # next model in the chain that can start sooner (fallback on rate limit, before any 429).
    rate_limit_max_wait_s: float = 5.0


class AllModelsRateLimited(LLMRateLimited):
    """Every model in the step's chain is at its rate limit beyond the request's deadline."""


class Gateway:
    def __init__(
        self,
        models: dict[str, ModelConfig],
        chains: dict[str, list[str]],
        client: LLMClient,
        meter: CostMeter | None = None,
        policy: RetryPolicy = RetryPolicy(),
        sleep=asyncio.sleep,
        jitter=random.random,
    ) -> None:
        unknown = {m for chain in chains.values() for m in chain} - set(models)
        if unknown:
            raise ValueError(f"model chain references unknown model ids: {sorted(unknown)}")
        self.models = models
        self.chains = chains
        self.client = client
        self.meter = meter or CostMeter()
        self.policy = policy
        self.limiters = {m.id: ModelLimiter(m.requests_per_minute, m.tokens_per_minute) for m in models.values()}
        self._sleep = sleep
        self._jitter = jitter
        # "Never overspend" holds only if the reservation is an upper bound. Providers add chat-template
        # tokens we cannot see, so each model's hidden per-call overhead is learned from the token
        # counts it reports and added to later reservations (it only ever grows: stays conservative).
        self._input_overhead: dict[str, int] = {m: 0 for m in models}
        self.overruns = 0  # calls whose real cost exceeded the reservation (should stay 0)
        self.records: deque[CallRecord] = deque(maxlen=10_000)
        self.diverted: dict[str, int] = {m: 0 for m in models}  # calls passed over because the model was at its limit

    @staticmethod
    def usable(cfg: ModelConfig) -> bool:
        return not cfg.api_key_env or bool(os.getenv(cfg.api_key_env))

    def chain(self, step: str) -> list[ModelConfig]:
        if step not in self.chains:
            raise ValueError(f"no models configured for step {step!r}")
        return [self.models[m] for m in self.chains[step]]

    def _delay(self, exc: LLMError, attempt: int) -> float:
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is not None:
            return min(float(retry_after), self.policy.max_delay_s)
        backoff = self.policy.base_delay_s * (2**attempt)
        return min(backoff, self.policy.max_delay_s) + self._jitter() * self.policy.base_delay_s

    async def complete(
        self, step: str, system: str, user: str, max_tokens: int, budget: RequestBudget, skip: set[str] = frozenset()
    ) -> LLMResponse:
        """`skip`: models the caller already found unusable for this request (e.g. invalid output)."""
        chain = [cfg for cfg in self.chain(step) if self.usable(cfg) and cfg.id not in skip]
        if not chain:
            missing = list(dict.fromkeys(cfg.api_key_env for cfg in self.chain(step)))
            raise NoModelAvailable(f"step {step!r}: no usable model; set one of the env vars {missing}")

        base_in = estimate_tokens(system) + estimate_tokens(user)
        chain = self._order_by_capacity(step, chain, base_in, max_tokens, budget)
        last: LLMError | None = None
        for pos, cfg in enumerate(chain):
            limiter = self.limiters[cfg.id]
            has_fallback = pos < len(chain) - 1
            for attempt in range(self.policy.max_retries + 1):
                if self._remaining(budget) == 0.0:
                    raise LLMTimeout(f"step {step!r}: request deadline passed") from last
                est_in = base_in + self._input_overhead[cfg.id]
                reservation = await self.meter.reserve(budget, cfg.cost_usd(est_in, max_tokens))  # may raise BudgetExceeded
                tokens = None
                started = None
                try:
                    try:
                        tokens = await asyncio.wait_for(limiter.acquire(est_in + max_tokens), self._remaining(budget))
                    except asyncio.TimeoutError:
                        await self.meter.settle(budget, reservation, 0.0)
                        last = AllModelsRateLimited(f"{cfg.id}: rate limit wait would pass the request deadline")
                        break  # no time left on this model; try the next (it fails fast if none has room)
                    started = time.monotonic()
                    resp = await self.client.complete(self._capped(cfg, budget, pos == 0 and has_fallback), system, user, max_tokens=max_tokens)
                except RETRYABLE as exc:
                    self.records.append(CallRecord(step, cfg.id, started or time.monotonic(), type(exc).__name__))
                    billed = started is not None and isinstance(exc, (LLMTimeout, LLMResponseError))
                    # A malformed reply was generated in full; a call that timed out returned nothing, so
                    # only its input may have been billed. Charging a hang its maximum output would leave
                    # the fallback no room under the request cap.
                    charge = 0.0
                    if billed:
                        charge = cfg.cost_usd(est_in, 0) if isinstance(exc, LLMTimeout) else reservation.amount_usd
                    await self.meter.settle(budget, reservation, charge)
                    if tokens is not None:
                        limiter.settle(tokens, est_in + max_tokens if billed else 0)
                    last = exc
                    log.warning("%s: %s attempt %d failed after %.0fs: %s", step, cfg.id, attempt + 1,
                                time.monotonic() - started if started else 0.0, type(exc).__name__)
                    if isinstance(exc, LLMTimeout) and has_fallback:
                        break  # a hung model is unlikely to answer on a retry: give the time to the next one
                    if attempt < self.policy.max_retries:
                        await self._sleep(self._delay(exc, attempt))
                        continue
                    break  # this model keeps failing: fall back to the next one
                except LLMRequestError as exc:
                    self.records.append(CallRecord(step, cfg.id, started or time.monotonic(), type(exc).__name__))
                    await self.meter.settle(budget, reservation, 0.0)
                    if tokens is not None:
                        limiter.settle(tokens, 0)
                    last = exc
                    break  # retrying the same request on the same model cannot help
                except BaseException:
                    await self.meter.settle(budget, reservation, reservation.amount_usd if started is not None else 0.0)
                    if tokens is not None:
                        limiter.settle(tokens, est_in + max_tokens if started is not None else 0)
                    raise
                if resp.cost_usd > reservation.amount_usd + 1e-12:
                    self.overruns += 1
                if resp.input_tokens > est_in:
                    excess = resp.input_tokens - base_in
                    self._input_overhead[cfg.id] = max(self._input_overhead[cfg.id], int(excess * 1.1) + 1)
                await self.meter.settle(budget, reservation, resp.cost_usd, resp.input_tokens, resp.output_tokens)
                limiter.settle(tokens, resp.input_tokens + resp.output_tokens)
                budget.calls.append((step, cfg.id))
                budget.cost_by_step[step] = budget.cost_by_step.get(step, 0.0) + resp.cost_usd
                self.records.append(CallRecord(step, cfg.id, started, "ok", resp.input_tokens, resp.output_tokens))
                return resp
        assert last is not None
        raise last

    def worst_call_usd(self, step: str, input_tokens: int, max_tokens: int, whole_chain: bool = False) -> float:
        """What a call of this size reserves: on the step's first usable model, or the dearest in its chain."""
        chain = [cfg for cfg in self.chain(step) if self.usable(cfg)] or self.chain(step)
        return max(cfg.cost_usd(input_tokens + self._input_overhead[cfg.id], max_tokens) for cfg in (chain if whole_chain else chain[:1]))

    def _capped(self, cfg: ModelConfig, budget: RequestBudget, keep_half: bool) -> ModelConfig:
        """The model's own timeout, shortened so a call cannot outlive the request. The first model of a
        chain that has a fallback gets at most half of the time left; the fallback gets the rest."""
        remaining = self._remaining(budget)
        if remaining is None:
            return cfg
        limit = remaining / 2 if keep_half else remaining
        return replace(cfg, timeout_s=max(1.0, limit)) if limit < cfg.timeout_s else cfg

    def _remaining(self, budget: RequestBudget) -> float | None:
        return None if budget.deadline is None else max(0.0, budget.deadline - time.monotonic())

    def _order_by_capacity(
        self, step: str, chain: list[ModelConfig], base_in: int, max_tokens: int, budget: RequestBudget
    ) -> list[ModelConfig]:
        """Fallback on rate limit: models that can start within `rate_limit_max_wait_s` keep their
        chain order and go first; models at their limit follow, soonest-free first. If even the
        soonest cannot start before the request's deadline, fail now with a 429 instead of waiting."""
        waits = {
            cfg.id: self.limiters[cfg.id].estimated_wait(base_in + self._input_overhead[cfg.id] + max_tokens)
            for cfg in chain
        }
        ready = [cfg for cfg in chain if waits[cfg.id] <= self.policy.rate_limit_max_wait_s]
        busy = sorted((cfg for cfg in chain if cfg not in ready), key=lambda c: waits[c.id])
        if ready:
            for cfg in chain:  # models ahead of the first ready one were passed over
                if cfg in ready:
                    break
                self.diverted[cfg.id] += 1
        remaining = self._remaining(budget)
        if not ready and remaining is not None and waits[busy[0].id] > remaining:
            raise AllModelsRateLimited(
                f"step {step!r}: every model is at its rate limit; the soonest frees up in "
                f"{waits[busy[0].id]:.0f}s, after the request deadline",
                retry_after=waits[busy[0].id],
            )
        return ready + busy
