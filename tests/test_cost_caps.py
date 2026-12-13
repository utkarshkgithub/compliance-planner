"""Per-request cost caps: sized from the configured models' prices by default, so a costlier model works with
the shipped settings; a cap set too low fails before spending, with a message naming what to raise; checks are
never silently priced out; and `optimize` never picks a model the service would refuse."""

import asyncio
import json
import logging
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from compliance_planner import config, pipeline
from compliance_planner import evaluation as ev
from compliance_planner.app import app
from compliance_planner.evaluation import GoldCitation, Scenario
from compliance_planner.index import Chunk
from compliance_planner.llm import LLMResponse, LLMTimeout, ModelConfig
from compliance_planner.llm.budget import BudgetExceeded, RequestCapExceeded
from compliance_planner.llm.gateway import Gateway
from compliance_planner.optimize import optimize_models
from compliance_planner.pipeline import STEPS, Planner
from compliance_planner.precedence import load_manifest
from compliance_planner.service import effective_cap, log_cost_caps

MANIFEST = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml")
DOC = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"
QUOTE = "not permit open APIs and allow access only through a unique vendor client specific API key"
CHUNK = Chunk("01:p3:c0", DOC, 3, "3", f"Brokers shall {QUOTE} and static IP whitelisted by the broker.")
SCENARIO = "A fintech app wants to place orders for its users through a broker's API using one shared API key."

CHEAP = (0.5, 2.5)  # the current draft model's price per million tokens (in, out)
CLAUDE_EXAMPLE = (3.0, 15.0)  # the Anthropic example in config/models.yaml


def _model(mid: str, price: tuple[float, float]) -> ModelConfig:
    return ModelConfig(mid, "openai", "http://x/v1", "", mid, price[0], price[1], 600, 10_000_000)


class FakeIndex:
    def search(self, query, allowed_docs, k=8, pool=50):
        return [CHUNK]

    def embed_query(self, query):
        return np.zeros(3, dtype=np.float32)

    def nearest_in_doc(self, doc, query_vec, k=2):
        return []


DRAFT = json.dumps(
    {
        "plan": [{"step": "Get a unique API key per user", "why": "Open APIs are not allowed", "citations": [{"source": "S1", "quote": QUOTE}]}],
        "not_allowed": [],
        "open_questions": [{"question": "What fee may the broker charge?", "why_unclear": "Not stated"}],
    }
)


class FakeLLM:
    """Answers each step by its system prompt. `worst=True` bills every call at its full output allowance;
    `broken` lists steps whose first reply is not JSON, so they need a second call."""

    def __init__(self, worst: bool = False, broken: set[str] = frozenset(), hang: set[str] = frozenset()) -> None:
        self.worst, self.broken, self.hang = worst, set(broken), set(hang)
        self.calls: list[str] = []

    async def complete(self, cfg, system, user, max_tokens=2048):
        step = {
            pipeline.PLAN_SYSTEM: "plan",
            pipeline.SUPPORT_SYSTEM: "support",
            pipeline.RESOLVE_SYSTEM: "resolve",
        }.get(system, "decompose")
        self.calls.append(step)
        if step in self.hang:
            raise LLMTimeout(f"{cfg.id}: timed out")
        text = {
            "decompose": '{"queries": ["unique API key per client"]}',
            "plan": DRAFT,
            "support": '{"results": [{"id": 1, "supported": true}]}',
            "resolve": '{"results": [{"id": 1, "settled": false}]}',
        }[step]
        if step in self.broken:
            self.broken.discard(step)
            text = "not json"
        out = max_tokens if self.worst else {"plan": 3000}.get(step, 300)
        inp = (len(system) + len(user)) // 3
        return LLMResponse(text, inp, out, cfg.id, cfg.cost_usd(inp, out), 5)


def _planner(price: tuple[float, float], llm: FakeLLM, chains: dict[str, list[ModelConfig]] | None = None) -> Planner:
    chains = chains or {s: [_model("m", price)] for s in STEPS}
    models = {m.id: m for c in chains.values() for m in c}
    gateway = Gateway(models, {s: [m.id for m in c] for s, c in chains.items()}, llm)
    return Planner(FakeIndex(), MANIFEST, gateway)  # type: ignore[arg-type]


AUTO = SimpleNamespace(default_max_cost_usd=None, per_request_cap_usd=None)  # nothing set in .env
OLD_DEFAULTS = SimpleNamespace(default_max_cost_usd=0.05, per_request_cap_usd=0.10)


# ---- settings ------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "  ", "auto", "AUTO"])
def test_an_unset_or_auto_cap_means_size_it_from_the_models(monkeypatch, raw) -> None:
    monkeypatch.setattr(config, "_load_dotenv", lambda: None)
    for name in ("DEFAULT_MAX_COST_USD", "PER_REQUEST_CAP_USD"):
        if raw is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, raw)
    s = config.load_settings()
    assert s.default_max_cost_usd is None and s.per_request_cap_usd is None


def test_a_cap_set_in_env_is_used_and_bad_values_name_the_variable(monkeypatch) -> None:
    monkeypatch.setattr(config, "_load_dotenv", lambda: None)
    monkeypatch.setenv("DEFAULT_MAX_COST_USD", "0.25")
    monkeypatch.setenv("PER_REQUEST_CAP_USD", "0.5")
    s = config.load_settings()
    assert (s.default_max_cost_usd, s.per_request_cap_usd) == (0.25, 0.5)
    for bad in ("cheap", "-1", "nan", "inf"):
        monkeypatch.setenv("PER_REQUEST_CAP_USD", bad)
        with pytest.raises(ValueError, match="PER_REQUEST_CAP_USD"):
            config.load_settings()


def test_effective_cap_rules() -> None:
    calls = 0

    def auto() -> float:
        nonlocal calls
        calls += 1
        return 0.40

    assert effective_cap(AUTO, None, auto) == 0.40  # default: what one answer can cost
    assert effective_cap(AUTO, 0.10, auto) == 0.10  # a request may lower it
    assert effective_cap(AUTO, 5.0, auto) == 0.40  # but not raise it
    both = SimpleNamespace(default_max_cost_usd=0.05, per_request_cap_usd=0.10)
    calls = 0
    assert (effective_cap(both, None, auto), effective_cap(both, 1.0, auto)) == (0.05, 0.10)
    assert calls == 0  # caps set in .env do not need the models' prices
    only_default = SimpleNamespace(default_max_cost_usd=0.30, per_request_cap_usd=None)
    assert effective_cap(only_default, 1.0, auto) == 0.30  # the ceiling is the default
    only_ceiling = SimpleNamespace(default_max_cost_usd=None, per_request_cap_usd=2.0)
    assert (effective_cap(only_ceiling, None, auto), effective_cap(only_ceiling, 1.5, auto)) == (0.40, 1.5)


# ---- the cap follows the models' prices ------------------------------------------------------------


def test_auto_cap_scales_with_price_and_covers_the_dearest_fallback() -> None:
    cheap = _planner(CHEAP, FakeLLM())
    claude = _planner(CLAUDE_EXAMPLE, FakeLLM())
    assert 0.05 < cheap.answer_cost_bound() < 0.2
    assert claude.answer_cost_bound() > 0.5  # far above the old $0.05 / $0.10 defaults
    assert claude.answer_cost_bound() >= 2 * claude.checked_answer_usd()  # room for one retry of every call
    doubled = _planner((CLAUDE_EXAMPLE[0] * 2, CLAUDE_EXAMPLE[1] * 2), FakeLLM())
    assert doubled.answer_cost_bound() == pytest.approx(2 * claude.answer_cost_bound())
    # a pricier fallback raises the cap; the first-model figure stays that of the primary
    with_pricey_backup = _planner(
        CHEAP, FakeLLM(), {s: [_model("cheap", CHEAP), _model("pricey", CLAUDE_EXAMPLE)] for s in STEPS}
    )
    assert with_pricey_backup.answer_cost_bound() == pytest.approx(claude.answer_cost_bound())
    assert with_pricey_backup.checked_answer_usd() == pytest.approx(cheap.checked_answer_usd())


@pytest.mark.parametrize("price", [CHEAP, CLAUDE_EXAMPLE, (5.0, 25.0), (15.0, 75.0), (75.0, 300.0)])
def test_a_costlier_model_answers_with_the_default_settings(price) -> None:
    llm = FakeLLM()
    planner = _planner(price, llm)
    cap = effective_cap(AUTO, None, planner.answer_cost_bound)
    r = asyncio.run(planner.run(SCENARIO, cap)).response
    assert [s.step for s in r.plan] == ["Get a unique API key per user"]
    assert llm.calls == ["decompose", "plan", "support", "resolve"]  # both checks ran
    assert 0 < r.usage.cost_usd <= cap


@pytest.mark.parametrize("price", [CHEAP, CLAUDE_EXAMPLE, (15.0, 75.0)])
def test_the_auto_cap_holds_when_every_call_is_billed_in_full_and_made_twice(price) -> None:
    llm = FakeLLM(worst=True, broken={"decompose", "plan", "support", "resolve"})
    planner = _planner(price, llm)
    cap = effective_cap(AUTO, None, planner.answer_cost_bound)
    result = asyncio.run(planner.run(SCENARIO, cap))
    assert llm.calls == ["decompose"] * 2 + ["plan"] * 2 + ["support"] * 2 + ["resolve"] * 2
    assert not [d for d in result.dropped if d["kind"] in ("support_check_failed", "resolve_failed")]
    assert result.response.usage.cost_usd <= cap


def test_the_old_default_refuses_the_claude_example_before_the_draft_and_says_what_to_raise() -> None:
    llm = FakeLLM()
    planner = _planner(CLAUDE_EXAMPLE, llm)
    with pytest.raises(RequestCapExceeded) as info:
        asyncio.run(planner.run(SCENARIO, effective_cap(OLD_DEFAULTS, None, planner.answer_cost_bound)))
    assert llm.calls == ["decompose"]  # no draft was paid for
    msg = str(info.value)
    assert "cost cap ($0.0500) is too low for a checked answer" in msg
    assert "DEFAULT_MAX_COST_USD" in msg and "PER_REQUEST_CAP_USD" in msg and "max_cost_usd" in msg


# ---- checks are never priced out silently ------------------------------------------------------------


def test_a_cap_that_pays_for_the_draft_but_not_its_checks_is_refused_up_front() -> None:
    probe = _planner(CLAUDE_EXAMPLE, FakeLLM())
    draft_only = probe._gateway.worst_call_usd("plan", probe._draft_input_tokens, pipeline.DRAFT_MAX_TOKENS)
    cap = draft_only + 0.01  # before: the draft was bought, then both checks were skipped
    llm = FakeLLM()
    with pytest.raises(RequestCapExceeded, match="checked answer"):
        asyncio.run(_planner(CLAUDE_EXAMPLE, llm).run(SCENARIO, cap))
    assert "plan" not in llm.calls


def test_a_check_that_times_out_is_logged_not_silent(caplog) -> None:
    llm = FakeLLM(hang={"support", "resolve"})
    planner = _planner(CHEAP, llm)
    with caplog.at_level(logging.WARNING, logger="compliance_planner.pipeline"):
        result = asyncio.run(planner.run(SCENARIO, effective_cap(AUTO, None, planner.answer_cost_bound)))
    assert [s.step for s in result.response.plan] == ["Get a unique API key per user"]  # code-checked quotes kept
    assert "support check skipped (LLMTimeout" in caplog.text and "claims returned unchecked" in caplog.text
    assert "open-question check skipped (LLMTimeout" in caplog.text


# ---- through the API -------------------------------------------------------------------------------


def _api(planner: Planner, settings) -> tuple[TestClient, list[float]]:
    seen: list[float] = []
    run = planner.run

    async def recording(scenario: str, cap: float):
        seen.append(cap)
        return await run(scenario, cap)

    planner.run = recording  # type: ignore[method-assign]
    app.state.planner = planner
    app.state.settings = settings
    return TestClient(app, raise_server_exceptions=False), seen


def test_api_answers_with_the_claude_example_under_the_shipped_settings() -> None:
    planner = _planner(CLAUDE_EXAMPLE, FakeLLM())
    client, seen = _api(planner, AUTO)
    r = client.post("/v1/plan", json={"scenario": SCENARIO})
    assert r.status_code == 200 and r.json()["plan"][0]["step"] == "Get a unique API key per user"
    assert seen == [pytest.approx(planner.answer_cost_bound())]
    client.post("/v1/plan", json={"scenario": SCENARIO, "max_cost_usd": 100.0})
    assert seen[-1] == pytest.approx(planner.answer_cost_bound())  # cannot be raised past the ceiling


def test_api_refusal_is_a_402_that_names_the_settings() -> None:
    client, _ = _api(_planner(CLAUDE_EXAMPLE, FakeLLM()), OLD_DEFAULTS)
    r = client.post("/v1/plan", json={"scenario": SCENARIO})
    assert r.status_code == 402
    err = r.json()["error"]
    assert err["type"] == "budget_exceeded" and "PER_REQUEST_CAP_USD" in err["message"]
    client, _ = _api(_planner(CLAUDE_EXAMPLE, FakeLLM()), AUTO)
    r = client.post("/v1/plan", json={"scenario": SCENARIO, "max_cost_usd": 0.01})  # the caller's own lower cap
    assert (r.status_code, r.json()["error"]["type"]) == (402, "budget_exceeded")


# ---- startup message ------------------------------------------------------------------------------


def test_startup_says_the_cap_and_warns_when_a_set_cap_is_too_low(caplog) -> None:
    planner = _planner(CLAUDE_EXAMPLE, FakeLLM())
    with caplog.at_level(logging.INFO, logger="compliance_planner.service"):
        log_cost_caps(AUTO, planner)  # type: ignore[arg-type]
    assert "cost cap per request" in caplog.text and "auto" in caplog.text and "WARNING" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="compliance_planner.service"):
        log_cost_caps(OLD_DEFAULTS, planner)  # type: ignore[arg-type]
    warning = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning) == 1 and "402 budget_exceeded" in warning[0].getMessage()
    assert "DEFAULT_MAX_COST_USD" in warning[0].getMessage()


# ---- optimize picks only what the service will run ----------------------------------------------------


def _scenarios(n: int) -> list[Scenario]:
    return [
        Scenario(
            id=f"s{i}",
            scenario=SCENARIO,
            tags=("plan",),
            key_points=({"point": "unique API key per user", "section": "plan"},),
            citations=(GoldCitation(DOC, (3,)),),
            must_not_rely_on=(),
            must_not_include=(),
            expect_not_allowed=False,
            expect_open_question=False,
        )
        for i in range(n)
    ]


class OptimizeLLM(FakeLLM):
    """Only the pricey model drafts a usable plan. The judge finds the key point covered when the answer
    states it, nothing forbidden asserted, every claim supported and no open question settled."""

    JUDGE = {
        ev.JUDGE_COVERAGE_SYSTEM: ("covered", True),
        ev.JUDGE_FORBIDDEN_SYSTEM: ("asserted", False),
        ev.JUDGE_SUPPORT_SYSTEM: ("supported", True),
        ev.JUDGE_OPEN_SYSTEM: ("settled", False),
    }

    async def complete(self, cfg, system, user, max_tokens=2048):
        if system in self.JUDGE:
            key, value = self.JUDGE[system]
            if key == "covered":
                value = "Get a unique API key per user" in user  # the plan step, not the key point quoted in the prompt
            text = json.dumps({"results": [{"id": i, key: value} for i in range(1, 21)]})
            return LLMResponse(text, 100, 20, cfg.id, cfg.cost_usd(100, 20), 1)
        resp = await super().complete(cfg, system, user, max_tokens)
        if system == pipeline.PLAN_SYSTEM and cfg.id == "cheap":
            empty = '{"plan": [], "not_allowed": [], "open_questions": []}'
            return LLMResponse(empty, resp.input_tokens, resp.output_tokens, cfg.id, resp.cost_usd, 5)
        return resp


def _optimize(request_cap):
    return asyncio.run(
        optimize_models(
            models=[_model("cheap", CHEAP), _model("pricey", (15.0, 75.0))],
            judge=_model("judge", (0.1, 0.1)),
            scenarios=_scenarios(2),
            min_quality=0.5,
            budget_usd=100.0,
            index=FakeIndex(),  # type: ignore[arg-type]
            manifest=MANIFEST,
            llm=OptimizeLLM(),  # type: ignore[arg-type]
            request_cap=request_cap,
            sample_size=0,
            concurrency=2,
        )
    )


def test_optimize_never_picks_a_model_the_service_cap_refuses() -> None:
    out = _optimize(lambda planner: 0.05)  # a cap set in .env that the pricey model cannot meet
    pricey = [t for t in out.trials if "pricey" in t.steps.values() and t.steps["plan"] == "pricey"]
    assert pricey and all(t.cap_refusals > 0 and not t.passed for t in pricey)
    assert out.selected_steps["plan"] != "pricey" and out.met_min_quality is False
    assert out.budget_exhausted is False  # a refused request is a failed answer, not the end of the search


def test_optimize_picks_the_costlier_model_when_the_service_cap_is_sized_from_prices() -> None:
    out = _optimize(lambda planner: effective_cap(AUTO, None, planner.answer_cost_bound))
    assert out.met_min_quality is True and out.selected_steps["plan"] == "pricey"
    assert all(t.cap_refusals == 0 for t in out.trials)


def test_optimize_csv_reports_cap_refusals(tmp_path) -> None:
    from compliance_planner.optimize import write_optimize_csv

    out = _optimize(lambda planner: 0.05)
    write_optimize_csv(tmp_path / "o.csv", out)
    header, *rows = (tmp_path / "o.csv").read_text().splitlines()
    assert "cap_refusals" in header.split(",")
    assert any(int(r.split(",")[header.split(",").index("cap_refusals")]) > 0 for r in rows)


def test_total_budget_exhaustion_still_stops_the_search() -> None:
    assert issubclass(RequestCapExceeded, BudgetExceeded)  # still a 402 and still never retried
    out = asyncio.run(
        optimize_models(
            models=[_model("pricey", (15.0, 75.0))],
            judge=_model("judge", (0.1, 0.1)),
            scenarios=_scenarios(2),
            min_quality=0.5,
            budget_usd=0.01,
            index=FakeIndex(),  # type: ignore[arg-type]
            manifest=MANIFEST,
            llm=OptimizeLLM(),  # type: ignore[arg-type]
            request_cap=lambda planner: 1000.0,
            sample_size=0,
            concurrency=2,
        )
    )
    assert out.budget_exhausted is True and out.total_search_cost_usd <= 0.01


# ---- the bound counts every call in full ---------------------------------------------------------------


def _priced(plan=(0.0, 0.0), verify=(0.0, 0.0), decompose=(0.0, 0.0)) -> Planner:
    chains = {"decompose": [_model("d", decompose)], "plan": [_model("p", plan)], "verify": [_model("v", verify)]}
    return _planner(CHEAP, FakeLLM(), chains)


def test_the_bound_counts_each_call_at_its_full_output_allowance_and_twice() -> None:
    per_m = 1_000_000
    assert _priced(verify=(0, 10)).answer_cost_bound() == pytest.approx(
        pipeline.CALL_ATTEMPTS * 2 * pipeline.VERIFY_MAX_TOKENS * 10 / per_m  # support check + open-question check
    )
    assert _priced(plan=(0, 10)).answer_cost_bound() == pytest.approx(pipeline.CALL_ATTEMPTS * pipeline.DRAFT_MAX_TOKENS * 10 / per_m)
    assert _priced(decompose=(0, 10)).answer_cost_bound() == pytest.approx(
        pipeline.CALL_ATTEMPTS * pipeline.DECOMPOSE_MAX_TOKENS * 10 / per_m
    )
    assert _priced(verify=(0, 10)).checked_answer_usd() == pytest.approx(2 * pipeline.VERIFY_MAX_TOKENS * 10 / per_m)


def test_the_bound_covers_the_largest_draft_prompt_the_pipeline_builds() -> None:
    from compliance_planner.llm.gateway import estimate_tokens
    from compliance_planner.schemas import MAX_SCENARIO_CHARS

    planner = _priced(plan=(1, 0))
    in_force = [d for d in MANIFEST.docs if MANIFEST.in_force(d)]
    longest = max(in_force, key=lambda d: len(d) + len(MANIFEST.annotation(d)))  # longest header of any document
    per = pipeline.SOURCE_CHAR_BUDGET // pipeline.MAX_SOURCES
    sources = [
        Chunk(f"x:p{i}:c0", longest, 100 + i, "10.8", "x" * per, page_starts=((5, 101 + i),), heading="h" * 100)
        for i in range(pipeline.MAX_SOURCES)
    ]
    user = (
        f"Today's date: {MANIFEST.as_of}\n\nScenario:\n{'s' * MAX_SCENARIO_CHARS}\n\n"
        f"SOURCES:\n{planner._format_sources(sources)}"
    )
    largest = estimate_tokens(pipeline.PLAN_SYSTEM) + estimate_tokens(user)
    assert largest <= planner._draft_input_tokens


def test_a_trial_with_any_refused_answer_cannot_pass_even_with_high_quality() -> None:
    from compliance_planner.optimize.reports import to_trial

    rows = [{"error": None}] * 9 + [{"error": "RequestCapExceeded: this request's cost cap ($0.05) is too low"}]
    summary = {"quality": 0.9, "quality_unrounded": 0.9, "accuracy_pct": 90.0, "cost_per_answer_usd": 0.01}
    trial = to_trial("full", {s: "m" for s in STEPS}, {"summary": summary, "rows": rows}, 0.8, 0.1)
    assert (trial.cap_refusals, trial.passed) == (1, False)
    other_error = [{"error": None}] * 9 + [{"error": "LLMTimeout: slow"}]
    assert to_trial("full", {s: "m" for s in STEPS}, {"summary": summary, "rows": other_error}, 0.8, 0.1).passed
