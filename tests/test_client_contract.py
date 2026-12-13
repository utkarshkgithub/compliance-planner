"""The Python client's typed request against the real API app: same rules, same body, sync and async."""

import asyncio
import json
import pathlib
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "client" / "src"))

from compliance_planner_client import (  # noqa: E402
    AsyncCompliancePlannerClient,
    CompliancePlannerClient,
    InvalidRequestError,
    PlanRequest as ClientPlanRequest,
    PlanResponse as ClientPlanResponse,
)

from compliance_planner.app import app  # noqa: E402
from compliance_planner.pipeline import PlanResult  # noqa: E402
from compliance_planner.schemas import PlanRequest as ServerPlanRequest  # noqa: E402
from compliance_planner.schemas import PlanResponse, Usage  # noqa: E402


class RecordingPlanner:
    def __init__(self) -> None:
        self.seen: list[tuple[str, float]] = []

    async def run(self, scenario: str, max_cost_usd: float) -> PlanResult:
        self.seen.append((scenario, max_cost_usd))
        return PlanResult(PlanResponse(plan=[], not_allowed=[], open_questions=[], usage=Usage()), [], [])


def _install(planner: RecordingPlanner) -> None:
    # no lifespan: no index or model is needed
    app.state.planner = planner
    app.state.settings = SimpleNamespace(default_max_cost_usd=0.05, per_request_cap_usd=0.10)


def _sync_transport() -> httpx.MockTransport:
    server = TestClient(app, raise_server_exceptions=False)

    def forward(req: httpx.Request) -> httpx.Response:
        r = server.request(req.method, req.url.path, content=req.content, headers=dict(req.headers))
        return httpx.Response(r.status_code, content=r.content, headers=r.headers)

    return httpx.MockTransport(forward)


def test_client_request_schema_matches_the_server() -> None:
    client_schema = ClientPlanRequest.model_json_schema()
    server_schema = ServerPlanRequest.model_json_schema()
    for key in ("properties", "required"):
        assert client_schema.get(key) == server_schema.get(key)


CASES = [
    {"scenario": "A broker wants to offer APIs."},
    {"scenario": "   A broker wants to offer APIs.   ", "max_cost_usd": 0.02},
    {"scenario": "x" * 10, "max_cost_usd": 0},
    {"scenario": "x" * 4000, "max_cost_usd": 5.0},
    {"scenario": "too short"},
    {"scenario": "   padded   "},
    {"scenario": " " * 30},
    {"scenario": "x" * 4001},
    {"scenario": "A broker wants to offer APIs.", "max_cost_usd": -1},
    {"scenario": "A broker wants to offer APIs.", "max_cost_usd": "cheap"},
    {"max_cost_usd": 0.01},
]


@pytest.mark.parametrize("fields", CASES)
def test_client_and_server_accept_and_reject_the_same_requests(fields: dict) -> None:
    def accepts(model) -> bool:
        try:
            model.model_validate(fields)
            return True
        except ValidationError:
            return False

    assert accepts(ClientPlanRequest) == accepts(ServerPlanRequest)


def test_typed_request_reaches_the_planner_sync_and_async() -> None:
    planner = RecordingPlanner()
    _install(planner)
    requests = [
        ClientPlanRequest(scenario="  A broker wants to offer APIs.  "),
        ClientPlanRequest(scenario="A broker wants to offer APIs.", max_cost_usd=0.02),
        ClientPlanRequest(scenario="A broker wants to offer APIs.", max_cost_usd=5.0),
    ]
    expected = [("A broker wants to offer APIs.", 0.05), ("A broker wants to offer APIs.", 0.02), ("A broker wants to offer APIs.", 0.10)]

    with CompliancePlannerClient(max_retries=0, transport=_sync_transport()) as client:
        sync_results = [client.plan(r) for r in requests]
    assert planner.seen == expected

    planner.seen.clear()

    async def go() -> list[ClientPlanResponse]:
        async with AsyncCompliancePlannerClient(
            "http://test", max_retries=0, transport=httpx.ASGITransport(app=app)
        ) as client:
            return [await client.plan(r) for r in requests]

    async_results = asyncio.run(go())
    assert planner.seen == expected
    assert all(isinstance(r, ClientPlanResponse) for r in sync_results + async_results)


def test_plain_values_and_typed_request_send_the_same_body_to_the_server() -> None:
    planner = RecordingPlanner()
    _install(planner)
    with CompliancePlannerClient(max_retries=0, transport=_sync_transport()) as client:
        client.plan("A broker wants to offer APIs.", max_cost_usd=0.03)
        client.plan(ClientPlanRequest(scenario="A broker wants to offer APIs.", max_cost_usd=0.03))
    assert planner.seen == [("A broker wants to offer APIs.", 0.03)] * 2


def test_body_the_client_sends_is_valid_for_the_server() -> None:
    for fields in CASES[:4]:
        body = json.loads(json.dumps(ClientPlanRequest(**fields).model_dump(mode="json", exclude_none=True)))
        ServerPlanRequest.model_validate(body)


def test_request_the_server_would_reject_is_stopped_in_the_client() -> None:
    planner = RecordingPlanner()
    _install(planner)
    with CompliancePlannerClient(max_retries=0, transport=_sync_transport()) as client:
        with pytest.raises(InvalidRequestError):
            client.plan("too short")
    assert planner.seen == []
