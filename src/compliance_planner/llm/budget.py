"""Cost meter: reserve the worst case before a call, settle with the real cost after it.

Two caps apply to every call: the request's own cap and the process-wide total budget. Both are
checked under one lock at reservation time, so parallel requests cannot all see "enough left" at
once, and a call that could cross either cap is refused before any money is spent. Settling
releases the unused part of the reservation and records what was actually spent, so totals stay
exact under concurrency.
"""

import asyncio
import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    pass


class RequestCapExceeded(BudgetExceeded):
    """This request's own cost cap, not the total budget, is what refused the call."""


RAISE_CAP_HINT = (
    "Send a higher max_cost_usd, or raise DEFAULT_MAX_COST_USD and PER_REQUEST_CAP_USD "
    "(left unset, they are sized from the configured models' prices)."
)


@dataclass
class RequestBudget:
    cap_usd: float
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[tuple[str, str]] = field(default_factory=list)  # (step, model id) per successful call
    cost_by_step: dict[str, float] = field(default_factory=dict)  # USD spent per pipeline step
    deadline: float | None = None  # monotonic time after which no new model call may start waiting


@dataclass
class Reservation:
    amount_usd: float
    settled: bool = False


class CostMeter:
    def __init__(self, total_budget_usd: float = float("inf")) -> None:
        self.total_budget_usd = total_budget_usd
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = asyncio.Lock()

    @property
    def remaining_usd(self) -> float:
        return self.total_budget_usd - self.spent_usd - self.reserved_usd

    async def reserve(self, req: RequestBudget, max_cost_usd: float) -> Reservation:
        async with self._lock:
            if self.spent_usd + self.reserved_usd + max_cost_usd > self.total_budget_usd:
                log.warning(
                    "total budget $%.4f would be exceeded (spent $%.4f, reserved $%.4f, this call up to $%.4f)",
                    self.total_budget_usd, self.spent_usd, self.reserved_usd, max_cost_usd,
                )
                raise BudgetExceeded("the service's total LLM budget is used up")
            if req.spent_usd + req.reserved_usd + max_cost_usd > req.cap_usd:
                raise RequestCapExceeded(
                    f"this request's cost cap (${req.cap_usd:.4f}) is too low for the configured models: the next "
                    f"model call may cost up to ${max_cost_usd:.4f} and ${req.spent_usd:.4f} is already spent. {RAISE_CAP_HINT}"
                )
            self.reserved_usd += max_cost_usd
            req.reserved_usd += max_cost_usd
            return Reservation(max_cost_usd)

    async def settle(
        self, req: RequestBudget, res: Reservation, cost_usd: float, input_tokens: int = 0, output_tokens: int = 0
    ) -> None:
        """Replace a reservation with the real cost (0 for a call that failed before billing)."""
        async with self._lock:
            if res.settled:
                return
            res.settled = True
            self.reserved_usd -= res.amount_usd
            req.reserved_usd -= res.amount_usd
            self.spent_usd += cost_usd
            req.spent_usd += cost_usd
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            req.input_tokens += input_tokens
            req.output_tokens += output_tokens
