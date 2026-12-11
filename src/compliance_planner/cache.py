"""Exact-match response cache with single-flight, for repeated scenarios.

Correctness first: an entry is reused only for the same scenario (whitespace-normalised) under the
same configuration fingerprint (prompts, model per step, sampling, index, manifest). Any change to
those produces a different key, so a stale answer is never served. Near-duplicate ("semantic")
matching is deliberately not done: in this domain a one-word difference ("5 orders per second" vs
"15") changes the answer.

Single-flight: concurrent identical requests share one pipeline run instead of each paying for it.
Only successful results are stored; a failure is propagated to every waiter and not cached.
"""

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import hashlib
import json
import re
import time
from typing import Generic, TypeVar

T = TypeVar("T")
_WS_RE = re.compile(r"\s+")


def normalize_scenario(scenario: str) -> str:
    return _WS_RE.sub(" ", scenario).strip()


def fingerprint(parts: dict) -> str:
    """Stable hash of everything that can change an answer."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    coalesced: int = 0  # requests that waited on an identical in-flight request


class ResponseCache(Generic[T]):
    def __init__(self, max_entries: int = 512, ttl_s: float = 86_400.0) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.stats = CacheStats()
        self._entries: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._inflight: dict[str, asyncio.Future[T]] = {}

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.ttl_s > 0

    def key(self, scenario: str, config_fingerprint: str) -> str:
        return hashlib.sha256(f"{config_fingerprint}\n{normalize_scenario(scenario)}".encode()).hexdigest()

    def get(self, key: str) -> T | None:
        item = self._entries.get(key)
        if item is None:
            return None
        stored_at, value = item
        if time.monotonic() - stored_at > self.ttl_s:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: str, value: T) -> None:
        self._entries[key] = (time.monotonic(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    async def get_or_compute(
        self, key: str, compute: Callable[[], Awaitable[T]], rerun_on: tuple[type[Exception], ...] = ()
    ) -> tuple[T, bool]:
        """Return (value, from_cache). Runs `compute` at most once per key at a time."""
        if not self.enabled:
            return await compute(), False
        if (value := self.get(key)) is not None:
            self.stats.hits += 1
            return value, True
        if (pending := self._inflight.get(key)) is not None:
            self.stats.coalesced += 1
            try:
                return await asyncio.shield(pending), True
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
            except rerun_on:
                pass
            return await compute(), False

        self.stats.misses += 1
        future: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        try:
            value = await compute()
        except BaseException as exc:
            future.set_exception(exc)
            future.exception()  # mark retrieved: no "exception never retrieved" warning without waiters
            raise
        else:
            self.put(key, value)
            future.set_result(value)
            return value, False
        finally:
            self._inflight.pop(key, None)
