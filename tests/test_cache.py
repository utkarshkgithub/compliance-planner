import asyncio

import pytest

from compliance_planner.cache import ResponseCache
from compliance_planner.llm.budget import BudgetExceeded


def test_hit_after_miss_and_whitespace_normalisation() -> None:
    cache: ResponseCache[str] = ResponseCache()
    calls = 0

    async def compute() -> str:
        nonlocal calls
        calls += 1
        return "answer"

    async def go():
        k1 = cache.key("A broker  wants\nAPI access.", "cfg")
        k2 = cache.key(" A broker wants API access. ", "cfg")
        assert k1 == k2 and k1 != cache.key("A broker wants API access.", "other-cfg")
        assert await cache.get_or_compute(k1, compute) == ("answer", False)
        assert await cache.get_or_compute(k2, compute) == ("answer", True)

    asyncio.run(go())
    assert calls == 1 and (cache.stats.hits, cache.stats.misses) == (1, 1)


def test_concurrent_identical_requests_run_once() -> None:
    cache: ResponseCache[int] = ResponseCache()
    calls = 0

    async def compute() -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return 42

    async def go():
        return await asyncio.gather(*(cache.get_or_compute("k", compute) for _ in range(25)))

    results = asyncio.run(go())
    assert calls == 1
    assert [v for v, _ in results] == [42] * 25
    assert sum(not hit for _, hit in results) == 1 and cache.stats.coalesced == 24


def test_failures_reach_every_waiter_and_are_not_cached() -> None:
    cache: ResponseCache[int] = ResponseCache()
    calls = 0

    async def boom() -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        raise RuntimeError("provider down")

    async def go():
        results = await asyncio.gather(*(cache.get_or_compute("k", boom) for _ in range(5)), return_exceptions=True)
        assert all(isinstance(r, RuntimeError) for r in results)
        with pytest.raises(RuntimeError):
            await cache.get_or_compute("k", boom)  # nothing stored: the next request tries again

    asyncio.run(go())
    assert calls == 2


def test_ttl_expiry_lru_eviction_and_disable(monkeypatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr("compliance_planner.cache.time.monotonic", lambda: clock[0])
    cache: ResponseCache[str] = ResponseCache(max_entries=2, ttl_s=60)
    cache.put("a", "A")
    cache.put("b", "B")
    cache.get("a")  # touch a -> b becomes least recently used
    cache.put("c", "C")
    assert cache.get("b") is None and cache.get("a") == "A"
    clock[0] += 61
    assert cache.get("a") is None

    off: ResponseCache[str] = ResponseCache(max_entries=0)
    assert not off.enabled

    async def compute() -> str:
        return "x"

    assert asyncio.run(off.get_or_compute("k", compute)) == ("x", False)


def test_a_waiting_request_runs_itself_when_the_first_one_fails() -> None:
    cache: ResponseCache[str] = ResponseCache()
    started = asyncio.Event()

    async def leader() -> str:
        started.set()
        await asyncio.sleep(0.01)
        raise BudgetExceeded("cap of the first request hit")

    async def follower() -> str:
        return "answer"

    async def go():
        key = cache.key("A broker wants API access.", "cfg")
        first = asyncio.create_task(cache.get_or_compute(key, leader))
        await started.wait()
        second = await cache.get_or_compute(key, follower, rerun_on=(BudgetExceeded,))
        with pytest.raises(BudgetExceeded):
            await first
        return second

    assert asyncio.run(go()) == ("answer", False)
