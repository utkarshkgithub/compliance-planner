"""Per-model rate limiting over an exact sliding 60-second window, for requests and for tokens.

A token bucket was tried first and rejected: it admits a full burst and then refills, so up to
twice the limit can land inside one 60-second window, which is exactly what a provider counting
per minute rejects. Here a call waits until the sum over the last 60 seconds leaves room.

Token use is estimated before the call (prompt + max output) and corrected afterwards with the
real count, so a generous estimate does not keep capacity booked.
"""

import asyncio
from collections import deque
import time

WINDOW_S = 60.0


class _Entry:
    __slots__ = ("at", "amount")

    def __init__(self, at: float, amount: float) -> None:
        self.at = at
        self.amount = amount


class SlidingWindowLimiter:
    def __init__(self, limit_per_minute: float, clock=time.monotonic, sleep=asyncio.sleep, window_s: float = WINDOW_S) -> None:
        if limit_per_minute <= 0:
            raise ValueError("limit_per_minute must be > 0")
        self.limit = float(limit_per_minute)
        self.window_s = window_s  # 60 s in production; shorter only in tests
        self._clock = clock
        self._sleep = sleep
        self._entries: deque[_Entry] = deque()
        self._lock = asyncio.Lock()  # waiters are admitted in arrival order

    def _expire(self, now: float) -> float:
        while self._entries and self._entries[0].at <= now - self.window_s:
            self._entries.popleft()
        return sum(e.amount for e in self._entries)

    def _wait_for(self, amount: float, now: float) -> float:
        """Seconds until `amount` fits in the window (0 if it fits now). Caller holds the lock."""
        used = self._expire(now)
        if used + amount <= self.limit:
            return 0.0
        need, freed = used + amount - self.limit, 0.0
        for e in self._entries:
            freed += e.amount
            if freed >= need:
                return max(e.at + self.window_s - now, 1e-3)
        # More demand than one window can hold (only when queued calls are counted): roughly one
        # extra window per extra limit's worth of demand.
        return self.window_s * (1 + (need - freed) / self.limit)

    def _book(self, amount: float, now: float) -> _Entry:
        entry = _Entry(now, amount)
        self._entries.append(entry)
        return entry

    async def take(self, amount: float) -> _Entry:
        # A single call larger than the whole limit could never fit; it waits for an empty window.
        amount = min(float(amount), self.limit)
        async with self._lock:
            while (wait := self._wait_for(amount, self._clock())) > 0:
                await self._sleep(wait)
            return self._book(amount, self._clock())

    def adjust(self, entry: _Entry, actual: float) -> None:
        """Replace an estimate with the real amount once it is known."""
        entry.amount = max(0.0, float(actual))

    def used(self) -> float:
        return self._expire(self._clock())


class ModelLimiter:
    """Requests and tokens are admitted together, at one instant.

    Taking them one after the other lets calls hold a request slot while queueing for tokens and
    then start in a burst when tokens free up, which a provider counting per minute sees as a
    request-limit breach. (Found by the parallel load test: 55 calls in 60 s against a limit of 30.)
    """

    def __init__(
        self, requests_per_minute: int, tokens_per_minute: int, clock=time.monotonic, sleep=asyncio.sleep, window_s: float = WINDOW_S
    ) -> None:
        self.requests = SlidingWindowLimiter(requests_per_minute, clock=clock, sleep=sleep, window_s=window_s)
        self.tokens = SlidingWindowLimiter(tokens_per_minute, clock=clock, sleep=sleep, window_s=window_s)
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._queued_requests = 0  # calls waiting in acquire() (they are served first: FIFO)
        self._queued_tokens = 0.0

    def estimated_wait(self, estimated_tokens: int) -> float:
        """Seconds until a new call would be admitted, behind the calls already queued."""
        now = self._clock()
        amount = min(float(estimated_tokens), self.tokens.limit)
        return max(
            self.requests._wait_for(self._queued_requests + 1, now),
            self.tokens._wait_for(self._queued_tokens + amount, now),
        )

    async def acquire(self, estimated_tokens: int) -> _Entry:
        amount = min(float(estimated_tokens), self.tokens.limit)
        self._queued_requests += 1
        self._queued_tokens += amount
        try:
            async with self._lock:
                while True:
                    now = self._clock()
                    wait = max(self.requests._wait_for(1, now), self.tokens._wait_for(amount, now))
                    if wait <= 0:
                        self.requests._book(1, now)
                        return self.tokens._book(amount, now)
                    await self._sleep(wait)
        finally:
            self._queued_requests -= 1
            self._queued_tokens -= amount

    def settle(self, token_entry: _Entry, actual_tokens: int) -> None:
        self.tokens.adjust(token_entry, actual_tokens)
