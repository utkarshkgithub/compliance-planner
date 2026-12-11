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


def test_request_id_in_responses_errors_and_logs(caplog) -> None:
    import logging

    client = _client(StubPlanner())
    with caplog.at_level(logging.INFO, logger="compliance_planner.app"):
        r1 = client.get("/health")
        assert len(r1.headers["X-Request-ID"]) == 32
        r2 = client.post(
            "/v1/plan",
            headers={"X-Request-ID": "req-custom-42"},
            json={"scenario": "A broker wants to offer APIs."},
        )
        assert r2.headers["X-Request-ID"] == "req-custom-42"
        r3 = client.post("/v1/plan", headers={"X-Request-ID": "req-bad-422"}, json={"scenario": "          "})
        assert (r3.status_code, r3.json()["error"]["type"]) == (422, "invalid_request")
        assert r3.headers["X-Request-ID"] == "req-bad-422"
        r4 = client.get("/missing", headers={"X-Request-ID": "req-404"})
        assert (r4.status_code, r4.json()["error"]["type"]) == (404, "not_found")
        assert r4.headers["X-Request-ID"] == "req-404"

    assert any("req-custom-42" in rec.message and rec.request_id == "req-custom-42" for rec in caplog.records)


def test_whitespace_scenario_and_non_finite_cost_rejected() -> None:
    client = _client(StubPlanner())
    r = client.post("/v1/plan", json={"scenario": "          "})
    assert (r.status_code, r.json()["error"]["type"]) == (422, "invalid_request")
    r_inf = client.post("/v1/plan", content='{"scenario": "A broker wants to offer APIs.", "max_cost_usd": Infinity}')
    assert (r_inf.status_code, r_inf.json()["error"]["type"]) == (422, "invalid_request")


def test_bad_env_config_gives_clear_errors(monkeypatch) -> None:
    import pytest
    from compliance_planner.config import load_settings

    monkeypatch.setenv("DEFAULT_MAX_COST_USD", "not-a-float")
    with pytest.raises(ValueError, match="DEFAULT_MAX_COST_USD"):
        load_settings()

    monkeypatch.setenv("DEFAULT_MAX_COST_USD", "0.05")
    monkeypatch.setenv("MAX_RETRIES", "-1")
    with pytest.raises(ValueError, match="MAX_RETRIES"):
        load_settings()

    monkeypatch.setenv("MAX_RETRIES", "2")
    monkeypatch.setenv("AS_OF_DATE", "2026/12/09")
    with pytest.raises(ValueError, match="AS_OF_DATE"):
        load_settings()


def test_error_responses_keep_the_request_id_and_retry_after() -> None:
    from compliance_planner.llm import LLMRateLimited

    r = _client(StubPlanner(BudgetExceeded("cap hit"))).post(
        "/v1/plan", json={"scenario": "A broker wants to offer APIs."}, headers={"X-Request-ID": "abc"}
    )
    assert (r.status_code, r.headers.get("X-Request-ID")) == (402, "abc")
    r = _client(StubPlanner(LLMRateLimited("busy", retry_after=2.5))).post("/v1/plan", json={"scenario": "A broker wants to offer APIs."})
    assert (r.status_code, r.headers.get("Retry-After")) == (429, "3")
    assert r.headers.get("X-Request-ID")


def test_history_roundtrip(tmp_path) -> None:
    from compliance_planner.history import HistoryStore

    client = _client(StubPlanner())
    app.state.history = HistoryStore(tmp_path / "history.db")
    answer = {"plan": [], "not_allowed": [], "open_questions": [], "usage": {}}

    assert client.get("/v1/history").json() == []
    saved = client.post("/v1/history", json={"scenario": "A broker wants to offer APIs.", "response": answer})
    assert saved.status_code == 201
    run_id = saved.json()["id"]

    assert [item["id"] for item in client.get("/v1/history").json()] == [run_id]
    entry = client.get(f"/v1/history/{run_id}").json()
    assert entry["scenario"] == "A broker wants to offer APIs."
    assert entry["response"]["plan"] == [] and entry["cached"] is False

    assert client.delete(f"/v1/history/{run_id}").status_code == 204
    assert client.get(f"/v1/history/{run_id}").status_code == 404
    assert client.delete(f"/v1/history/{run_id}").json()["error"]["type"] == "not_found"


def test_plan_does_not_write_history(tmp_path) -> None:
    from compliance_planner.history import HistoryStore

    client = _client(StubPlanner())
    app.state.history = HistoryStore(tmp_path / "history.db")
    assert client.post("/v1/plan", json={"scenario": "A broker wants to offer APIs."}).status_code == 200
    assert client.get("/v1/history").json() == []
