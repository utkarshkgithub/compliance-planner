"""The one door every model call goes through.

For a pipeline step it walks the step's model chain (chosen model first, then fallbacks) and for
each attempt: reserve the worst-case cost against the request cap and the total budget -> wait
for the model's rate limits -> call -> settle the real cost. Retryable failures (429, 5xx,
timeouts, connection errors, malformed bodies) are retried with exponential backoff and jitter,
honouring Retry-After; when a model keeps failing, the next model in the chain is tried. A 4xx
rejection is not retried on the same model (it will not get better) but still falls back. Budget
errors are never retried or bypassed. Models whose API key is not set are skipped.
"""

import asyncio
from collections import deque
from dataclasses import dataclass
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
            missing = [cfg.api_key_env for cfg in self.chain(step)]
            raise NoModelAvailable(f"step {step!r}: no usable model; set one of the env vars {missing}")

        base_in = estimate_tokens(system) + estimate_tokens(user)
        last: LLMError | None = None
        for cfg in chain:
            limiter = self.limiters[cfg.id]
            for attempt in range(self.policy.max_retries + 1):
                est_in = base_in + self._input_overhead[cfg.id]
                reservation = await self.meter.reserve(budget, cfg.cost_usd(est_in, max_tokens))  # may raise BudgetExceeded
                tokens = None
                started = None
                try:
                    tokens = await limiter.acquire(est_in + max_tokens)
                    started = time.monotonic()
                    resp = await self.client.complete(cfg, system, user, max_tokens=max_tokens)
                except RETRYABLE as exc:
                    self.records.append(CallRecord(step, cfg.id, started or time.monotonic(), type(exc).__name__))
                    await self.meter.settle(budget, reservation, 0.0)
                    if tokens is not None:
                        limiter.settle(tokens, 0)
                    last = exc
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
                    await self.meter.settle(budget, reservation, 0.0)
                    raise
                if resp.cost_usd > reservation.amount_usd + 1e-12:
                    self.overruns += 1
                if resp.input_tokens > est_in:
                    excess = resp.input_tokens - base_in
                    self._input_overhead[cfg.id] = max(self._input_overhead[cfg.id], int(excess * 1.1) + 1)
                await self.meter.settle(budget, reservation, resp.cost_usd, resp.input_tokens, resp.output_tokens)
                limiter.settle(tokens, resp.input_tokens + resp.output_tokens)
                budget.calls.append((step, cfg.id))
                self.records.append(CallRecord(step, cfg.id, started, "ok", resp.input_tokens, resp.output_tokens))
                return resp
        assert last is not None
        raise last
