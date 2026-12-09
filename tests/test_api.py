from types import SimpleNamespace

from fastapi.testclient import TestClient

from compliance_planner.app import app
from compliance_planner.llm import LLMTimeout
from compliance_planner.pipeline import BudgetExceeded, PlanResult
from compliance_planner.schemas import PlanResponse, Usage


class StubPlanner:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.caps: list[float] = []

    async def run(self, scenario: str, max_cost_usd: float) -> PlanResult:
        self.caps.append(max_cost_usd)
        if self.exc:
            raise self.exc
        return PlanResult(PlanResponse(plan=[], not_allowed=[], open_questions=[], usage=Usage()), [], [])


def _client(planner: StubPlanner) -> TestClient:
    # no `with`: skip the lifespan so no index or model is needed
    app.state.planner = planner
    app.state.settings = SimpleNamespace(default_max_cost_usd=0.05, per_request_cap_usd=0.10)
    return TestClient(app, raise_server_exceptions=False)


def test_health() -> None:
    assert _client(StubPlanner()).get("/health").json() == {"status": "ok"}


def test_plan_ok_uses_default_cap() -> None:
    planner = StubPlanner()
    r = _client(planner).post("/v1/plan", json={"scenario": "A broker wants to offer APIs."})
    assert r.status_code == 200
    assert set(r.json()) == {"plan", "not_allowed", "open_questions", "usage"}
    assert planner.caps == [0.05]
    assert r.headers["X-Cache"] == "miss"  # cache status is a header, so the JSON shape stays exact


def test_invalid_request_envelope() -> None:
    r = _client(StubPlanner()).post("/v1/plan", json={"scenario": "short"})
    assert r.status_code == 422
    assert r.json()["error"]["type"] == "invalid_request"


def test_budget_and_timeout_errors_map_to_envelope() -> None:
    r = _client(StubPlanner(BudgetExceeded("cap hit"))).post("/v1/plan", json={"scenario": "A broker wants to offer APIs.", "max_cost_usd": 0.01})
    assert (r.status_code, r.json()["error"]["type"]) == (402, "budget_exceeded")
    r = _client(StubPlanner(LLMTimeout("slow"))).post("/v1/plan", json={"scenario": "A broker wants to offer APIs."})
    assert (r.status_code, r.json()["error"]["type"]) == (504, "upstream_timeout")


def test_request_cannot_raise_its_cap_above_the_configured_ceiling() -> None:
    planner = StubPlanner()
    _client(planner).post("/v1/plan", json={"scenario": "A broker wants to offer APIs.", "max_cost_usd": 5.0})
    assert planner.caps == [0.10]
