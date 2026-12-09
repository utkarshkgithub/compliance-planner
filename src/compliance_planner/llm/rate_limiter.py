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
    def __init__(self, limit_per_minute: float, clock=time.monotonic, sleep=asyncio.sleep) -> None:
        if limit_per_minute <= 0:
            raise ValueError("limit_per_minute must be > 0")
        self.limit = float(limit_per_minute)
        self._clock = clock
        self._sleep = sleep
        self._entries: deque[_Entry] = deque()
        self._lock = asyncio.Lock()  # waiters are admitted in arrival order

    def _expire(self, now: float) -> float:
        while self._entries and self._entries[0].at <= now - WINDOW_S:
            self._entries.popleft()
        return sum(e.amount for e in self._entries)

    async def take(self, amount: float) -> _Entry:
        # A single call larger than the whole limit could never fit; it waits for an empty window.
        amount = min(float(amount), self.limit)
        async with self._lock:
            while True:
                now = self._clock()
                used = self._expire(now)
                if used + amount <= self.limit:
                    entry = _Entry(now, amount)
                    self._entries.append(entry)
                    return entry
                # Wait until enough of the oldest usage leaves the window.
                need, freed, wait_until = used + amount - self.limit, 0.0, now
                for e in self._entries:
                    freed += e.amount
                    wait_until = e.at + WINDOW_S
                    if freed >= need:
                        break
                await self._sleep(max(wait_until - now, 1e-3))

    def adjust(self, entry: _Entry, actual: float) -> None:
        """Replace an estimate with the real amount once it is known."""
        entry.amount = max(0.0, float(actual))

    def used(self) -> float:
        return self._expire(self._clock())


class ModelLimiter:
    def __init__(self, requests_per_minute: int, tokens_per_minute: int, **kw) -> None:
        self.requests = SlidingWindowLimiter(requests_per_minute, **kw)
        self.tokens = SlidingWindowLimiter(tokens_per_minute, **kw)

    async def acquire(self, estimated_tokens: int) -> _Entry:
        await self.requests.take(1)
        return await self.tokens.take(estimated_tokens)

    def settle(self, token_entry: _Entry, actual_tokens: int) -> None:
        self.tokens.adjust(token_entry, actual_tokens)
