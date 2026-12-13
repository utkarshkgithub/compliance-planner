import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from compliance_planner_client import (
    APIConnectionError,
    APITimeoutError,
    AsyncCompliancePlannerClient,
    BudgetExceededError,
    CompliancePlannerError,
    CompliancePlannerClient,
    InvalidRequestError,
    ModelOutputInvalidError,
    PlanRequest,
    PlanResponse,
    RateLimitedError,
    ResponseError,
    ServerError,
    ServiceUnavailableError,
    UpstreamError,
    UpstreamRejectedError,
    UpstreamTimeoutError,
)

PLAN_BODY = {
    "plan": [
        {
            "step": "Register the algo",
            "why": "Every algo needs an exchange ID.",
            "citations": [{"document": "01_SEBI", "page": 3, "quote": "Every algo order shall be tagged."}],
        }
    ],
    "not_allowed": [
        {
            "what": "Shared API key",
            "alternative": "Per-client API key",
            "citations": [{"document": "03_NSE", "page": 2, "quote": "Open APIs are prohibited."}],
        }
    ],
    "open_questions": [{"question": "Fee amount?", "why_unclear": "Not in circulars."}],
    "usage": {
        "cost_usd": 0.012,
        "input_tokens": 1200,
        "output_tokens": 350,
        "latency_ms": 840,
        "models": [{"step": "plan", "model": "qwen3-8b"}],
    },
}


def test_sync_health_and_plan() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/health":
            return httpx.Response(200, json={"status": "ok"})
        assert req.url.path == "/api/v1/plan"
        assert req.headers["X-Key"] == "k"
        assert json.loads(req.content) == {"scenario": "A broker offers APIs.", "max_cost_usd": 0.05}
        return httpx.Response(200, json=PLAN_BODY, headers={"X-Cache": "hit"})

    with CompliancePlannerClient(
        "https://example.test/api/", headers={"X-Key": "k"}, transport=httpx.MockTransport(handler)
    ) as client:
        assert client.health().status == "ok"
        res = client.plan("A broker offers APIs.", max_cost_usd=0.05)

    assert isinstance(res, PlanResponse)
    assert res.cached is True
    assert set(res.model_dump()) == {"plan", "not_allowed", "open_questions", "usage"}
    assert res.plan[0].citations[0].document == "01_SEBI"
    assert res.usage.models[0].model == "qwen3-8b"


def test_async_plan_and_concurrency() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        assert set(json.loads(req.content)) == {"scenario"}
        return httpx.Response(200, json=PLAN_BODY, headers={"X-Cache": "miss"})

    async def go():
        async with AsyncCompliancePlannerClient(transport=httpx.MockTransport(handler)) as client:
            health = await client.health()
            plans = await asyncio.gather(*(client.plan(f"Scenario {i} for broker API.") for i in range(5)))
            return health, plans

    health, plans = asyncio.run(go())
    assert health.status == "ok"
    assert len(plans) == 5 and all(p.cached is False for p in plans)


@pytest.mark.parametrize(
    ("status", "error_type", "exc_cls"),
    [
        (422, "invalid_request", InvalidRequestError),
        (402, "budget_exceeded", BudgetExceededError),
        (429, "rate_limited", RateLimitedError),
        (500, "internal_error", ServerError),
        (502, "upstream_error", UpstreamError),
        (502, "upstream_rejected", UpstreamRejectedError),
        (502, "model_output_invalid", ModelOutputInvalidError),
        (503, "service_unavailable", ServiceUnavailableError),
        (504, "upstream_timeout", UpstreamTimeoutError),
    ],
)
def test_error_mapping(status: int, error_type: str, exc_cls: type[Exception]) -> None:
    headers = {"Retry-After": "4"} if status == 429 else {}

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"type": error_type, "message": "boom"}}, headers=headers)

    with CompliancePlannerClient(max_retries=0, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(exc_cls) as info:
            client.plan("A broker offers APIs.")
    assert (info.value.status_code, info.value.error_type) == (status, error_type)
    if status == 429:
        assert info.value.retry_after == 4.0


def test_non_json_error_and_bad_200_body() -> None:
    with CompliancePlannerClient(
        max_retries=0, transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down"))
    ) as client:
        with pytest.raises(ServiceUnavailableError):
            client.health()

    calls = 0

    def bad_ok(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, text="not json")

    with CompliancePlannerClient(max_retries=2, transport=httpx.MockTransport(bad_ok)) as client:
        with pytest.raises(ResponseError):
            client.plan("A broker offers APIs.")
    assert calls == 1


def test_sync_retries_only_when_the_plan_cannot_have_run() -> None:
    delays: list[float] = []
    outcomes = [
        httpx.Response(429, json={"error": {"type": "rate_limited", "message": "slow"}}, headers={"Retry-After": "2"}),
        httpx.ConnectError("refused"),
        httpx.Response(503, json={"error": {"type": "service_unavailable", "message": "starting"}}),
        httpx.Response(200, json=PLAN_BODY),
    ]

    def handler(_req: httpx.Request) -> httpx.Response:
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    with CompliancePlannerClient(
        max_retries=3,
        retry_base_delay_s=0.5,
        retry_max_delay_s=5.0,
        sleep=delays.append,
        jitter=lambda: 0.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        res = client.plan("A broker offers APIs.")

    assert len(res.plan) == 1
    assert delays == [2.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "outcome",
    [
        httpx.ReadTimeout("slow"),
        httpx.Response(504, json={"error": {"type": "upstream_timeout", "message": "slow"}}),
        httpx.Response(502, json={"error": {"type": "upstream_error", "message": "down"}}),
        httpx.Response(429, json={"error": {"type": "rate_limited", "message": "busy"}}, headers={"Retry-After": "60"}),
    ],
)
def test_plan_is_not_resent_when_it_may_have_run_or_the_wait_is_too_long(outcome) -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with CompliancePlannerClient(max_retries=3, retry_max_delay_s=5.0, sleep=lambda _d: None, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(CompliancePlannerError):
            client.plan("A broker offers APIs.")
    assert calls == 1


def test_async_retries_and_non_retryable_errors() -> None:
    delays: list[float] = []

    async def record(d: float) -> None:
        delays.append(d)

    attempts = 0

    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"error": {"type": "service_unavailable", "message": "starting"}})

    async def fail_exhausted() -> None:
        async with AsyncCompliancePlannerClient(
            max_retries=2, retry_base_delay_s=1.0, sleep=record, jitter=lambda: 0.5,
            transport=httpx.MockTransport(timeout_handler),
        ) as client:
            await client.plan("A broker offers APIs.")

    with pytest.raises(ServiceUnavailableError):
        asyncio.run(fail_exhausted())
    assert attempts == 3 and delays == [1.5, 2.5]

    non_retry_calls = 0

    def bad_req(_req: httpx.Request) -> httpx.Response:
        nonlocal non_retry_calls
        non_retry_calls += 1
        return httpx.Response(402, json={"error": {"type": "budget_exceeded", "message": "cap"}})

    async def fail_fast() -> None:
        async with AsyncCompliancePlannerClient(
            max_retries=3, sleep=record, transport=httpx.MockTransport(bad_req)
        ) as client:
            await client.plan("A broker offers APIs.")

    with pytest.raises(BudgetExceededError):
        asyncio.run(fail_fast())
    assert non_retry_calls == 1


def test_async_transport_exceptions() -> None:
    async def go(exc: Exception) -> None:
        def handler(_req: httpx.Request) -> httpx.Response:
            raise exc

        async with AsyncCompliancePlannerClient(max_retries=0, transport=httpx.MockTransport(handler)) as client:
            await client.health()

    with pytest.raises(APITimeoutError):
        asyncio.run(go(httpx.ReadTimeout("timeout")))
    with pytest.raises(APIConnectionError):
        asyncio.run(go(httpx.ConnectError("refused")))


# --- typed request -------------------------------------------------------------------------------


def _recording_handler(bodies: list[dict]):
    def handler(req: httpx.Request) -> httpx.Response:
        assert (req.method, req.url.path) == ("POST", "/v1/plan")
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=PLAN_BODY)

    return handler


def test_sync_plan_takes_a_typed_request() -> None:
    bodies: list[dict] = []
    with CompliancePlannerClient(transport=httpx.MockTransport(_recording_handler(bodies))) as client:
        res = client.plan(PlanRequest(scenario="A broker offers APIs.", max_cost_usd=0.03))
        client.plan(PlanRequest(scenario="A broker offers APIs."))
    assert isinstance(res, PlanResponse) and res.plan[0].step == "Register the algo"
    # No max_cost_usd -> the field is left out, so the server applies its default cap.
    assert bodies == [{"scenario": "A broker offers APIs.", "max_cost_usd": 0.03}, {"scenario": "A broker offers APIs."}]


def test_async_plan_takes_a_typed_request_concurrently() -> None:
    bodies: list[dict] = []
    requests = [PlanRequest(scenario=f"Scenario {i} for broker API.", max_cost_usd=0.01 * i) for i in range(5)]

    async def go() -> list[PlanResponse]:
        async with AsyncCompliancePlannerClient(transport=httpx.MockTransport(_recording_handler(bodies))) as client:
            return await asyncio.gather(*(client.plan(r) for r in requests))

    results = asyncio.run(go())
    assert len(results) == 5 and all(isinstance(r, PlanResponse) for r in results)
    assert sorted(bodies, key=lambda b: b["scenario"]) == [r.model_dump(exclude_none=True) for r in requests]


def test_one_request_object_gives_the_same_body_sync_async_and_as_plain_values() -> None:
    request = PlanRequest(scenario="  A broker offers APIs.  ", max_cost_usd=0.02)
    sync_bodies: list[dict] = []
    async_bodies: list[dict] = []
    with CompliancePlannerClient(transport=httpx.MockTransport(_recording_handler(sync_bodies))) as client:
        client.plan(request)
        client.plan("  A broker offers APIs.  ", max_cost_usd=0.02)

    async def go() -> None:
        async with AsyncCompliancePlannerClient(transport=httpx.MockTransport(_recording_handler(async_bodies))) as client:
            await client.plan(request)
            await client.plan("  A broker offers APIs.  ", max_cost_usd=0.02)

    asyncio.run(go())
    expected = {"scenario": "A broker offers APIs.", "max_cost_usd": 0.02}  # stripped, as the server does
    assert sync_bodies == async_bodies == [expected, expected]
    assert request.scenario == "A broker offers APIs."  # the object was not changed by sending it


def test_zero_cost_cap_is_sent_not_dropped() -> None:
    bodies: list[dict] = []
    with CompliancePlannerClient(transport=httpx.MockTransport(_recording_handler(bodies))) as client:
        client.plan(PlanRequest(scenario="A broker offers APIs.", max_cost_usd=0))
    assert bodies == [{"scenario": "A broker offers APIs.", "max_cost_usd": 0.0}]


@pytest.mark.parametrize(
    "fields",
    [
        {"scenario": "too short"},
        {"scenario": "   short    "},
        {"scenario": " " * 50},
        {"scenario": "x" * 4001},
        {"scenario": "A broker offers APIs.", "max_cost_usd": -0.01},
        {"scenario": "A broker offers APIs.", "max_cost_usd": float("nan")},
        {"scenario": "A broker offers APIs.", "max_cost_usd": float("inf")},
        {"scenario": "A broker offers APIs.", "max_cost_usd": "cheap"},
        {"scenario": "A broker offers APIs.", "max_cots_usd": 0.01},  # misspelt field is an error, not ignored
        {"max_cost_usd": 0.01},
    ],
)
def test_invalid_typed_request_is_rejected_when_built(fields: dict) -> None:
    with pytest.raises(ValidationError):
        PlanRequest(**fields)


def test_scenario_length_bounds_match_the_server() -> None:
    assert PlanRequest(scenario="x" * 10).scenario == "x" * 10
    assert len(PlanRequest(scenario="x" * 4000).scenario) == 4000


def test_typed_request_is_immutable() -> None:
    request = PlanRequest(scenario="A broker offers APIs.")
    with pytest.raises(ValidationError):
        request.max_cost_usd = 5.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("scenario", "cost"),
    [("too short", None), (" " * 40, None), ("x" * 4001, None), ("A broker offers APIs.", -1.0), ("A broker offers APIs.", float("nan"))],
)
def test_invalid_plain_values_fail_before_sending_sync_and_async(scenario: str, cost: float | None) -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=PLAN_BODY)

    with CompliancePlannerClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(InvalidRequestError):
            client.plan(scenario, max_cost_usd=cost)

    async def go() -> None:
        async with AsyncCompliancePlannerClient(transport=httpx.MockTransport(handler)) as client:
            await client.plan(scenario, max_cost_usd=cost)

    with pytest.raises(InvalidRequestError):
        asyncio.run(go())
    assert calls == 0


def test_cost_given_twice_or_wrong_request_type_is_a_type_error() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=PLAN_BODY)

    request = PlanRequest(scenario="A broker offers APIs.")
    with CompliancePlannerClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TypeError, match="inside the PlanRequest"):
            client.plan(request, max_cost_usd=0.01)
        for bad in ({"scenario": "A broker offers APIs."}, None, 42):
            with pytest.raises(TypeError, match="PlanRequest or a str"):
                client.plan(bad)  # type: ignore[arg-type]

    async def go() -> None:
        async with AsyncCompliancePlannerClient(transport=httpx.MockTransport(handler)) as client:
            await client.plan(request, max_cost_usd=0.01)

    with pytest.raises(TypeError):
        asyncio.run(go())
    assert calls == 0


def test_typed_request_still_retries_and_maps_errors() -> None:
    delays: list[float] = []
    outcomes = [
        httpx.Response(429, json={"error": {"type": "rate_limited", "message": "slow"}}, headers={"Retry-After": "1"}),
        httpx.Response(200, json=PLAN_BODY),
    ]
    bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return outcomes.pop(0)

    request = PlanRequest(scenario="A broker offers APIs.", max_cost_usd=0.05)
    with CompliancePlannerClient(max_retries=2, sleep=delays.append, transport=httpx.MockTransport(handler)) as client:
        assert len(client.plan(request).plan) == 1
    assert delays == [1.0] and bodies == [request.model_dump()] * 2

    async def budget(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"type": "budget_exceeded", "message": "cap"}})

    async def go() -> None:
        async with AsyncCompliancePlannerClient(max_retries=0, transport=httpx.MockTransport(budget)) as client:
            await client.plan(request)

    with pytest.raises(BudgetExceededError):
        asyncio.run(go())
