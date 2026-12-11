import asyncio
import csv
import pathlib

import pytest

from compliance_planner.evaluation import GoldCitation, Scenario
from compliance_planner.llm import LLMResponse, ModelConfig
from compliance_planner.llm.budget import BudgetExceeded
from compliance_planner.optimize import (
    CSV_COLUMNS,
    TrialResult,
    blended_cost,
    optimize_models,
    select_pilot_scenarios,
    write_optimize_csv,
    write_selected_yaml,
)
from compliance_planner.pipeline import STEPS, chains_for_steps, load_selected
from compliance_planner.precedence import load_manifest


def _model(mid: str, price_in: float, price_out: float, key_env: str = "") -> ModelConfig:
    return ModelConfig(mid, "openai", "http://x/v1", key_env, mid, price_in, price_out, 600, 1_000_000)


def _scenarios(n_non_holdout: int = 8, n_holdout: int = 2) -> list[Scenario]:
    tags = [("plan",), ("not_allowed",), ("amended",), ("unsettled",)]
    out: list[Scenario] = []
    for i in range(n_non_holdout):
        out.append(
            Scenario(
                id=f"s{i+1:02d}",
                scenario=f"Scenario {i+1}",
                tags=tags[i % len(tags)],
                key_points=({"point": f"Point {i+1}", "section": "plan"},),
                citations=(GoldCitation("01_SEBI_2025-02-04_Retail-Algo-Framework.pdf", (2,)),),
                must_not_rely_on=(),
                must_not_include=(),
                expect_not_allowed=False,
                expect_open_question=False,
            )
        )
    for j in range(n_holdout):
        out.append(
            Scenario(
                id=f"h{j+1:02d}",
                scenario=f"Holdout {j+1}",
                tags=("plan", "holdout"),
                key_points=({"point": f"Holdout {j+1}", "section": "plan"},),
                citations=(GoldCitation("01_SEBI_2025-02-04_Retail-Algo-Framework.pdf", (2,)),),
                must_not_rely_on=(),
                must_not_include=(),
                expect_not_allowed=False,
                expect_open_question=False,
            )
        )
    return out


def test_select_pilot_excludes_holdout_and_balances_tags() -> None:
    scenarios = _scenarios(8, 2)
    pilot = select_pilot_scenarios(scenarios, sample_size=4)
    assert len(pilot) == 4
    assert all("holdout" not in s.tags for s in pilot)
    assert {s.tags[0] for s in pilot} == {"plan", "not_allowed", "amended", "unsettled"}


def test_optimizer_finds_cheapest_passing_combo_without_brute_force(tmp_path: pathlib.Path) -> None:
    models = [
        _model("m0", 0.05, 0.10),
        _model("m1", 0.15, 0.40),
        _model("m2", 0.50, 1.50),
        _model("m3", 2.00, 6.00),
        _model("m4", 4.00, 12.00),
    ]
    scenarios = _scenarios(8, 2)
    quality_by_plan = {"m0": 0.55, "m1": 0.72, "m2": 0.84, "m3": 0.88, "m4": 0.90}

    subsets: list[list[Scenario]] = []

    async def fake_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        subsets.append(subset)
        q = quality_by_plan[steps["plan"]]
        cost_ans = sum(blended_cost(next(m for m in models if m.id == steps[s])) * w for s, w in (("decompose", 0.05), ("plan", 0.85), ("verify", 0.10)))
        return TrialResult(
            stage=stage,
            steps=dict(steps),
            quality=q,
            accuracy=q,
            hallucination_rate=0.0,
            cost_per_answer_usd=round(cost_ans, 6),
            p50_ms=500,
            p95_ms=900,
            scenarios_run=len(subset),
            search_cost_usd=round(cost_ans * len(subset), 6),
            passed=q >= 0.8,
        )

    outcome = asyncio.run(
        optimize_models(
            models=models,
            judge=models[-1],
            scenarios=scenarios,
            min_quality=0.8,
            budget_usd=5.0,
            evaluate_fn=fake_eval,
            sample_size=4,
        )
    )
    assert outcome.met_min_quality is True
    assert outcome.selected_steps == {"decompose": "m0", "plan": "m2", "verify": "m0"}
    assert outcome.winner is not None and outcome.winner.stage == "full"
    assert all("holdout" not in sc.tags for sub in subsets for sc in sub)
    assert max(len(sub) for sub in subsets) == 8
    # Far fewer than 5^3 = 125 combinations were needed.
    assert len(outcome.trials) < 10

    selected_path = tmp_path / "selected.yaml"
    csv_path = tmp_path / "optimize.csv"
    write_selected_yaml(selected_path, outcome, min_quality=0.8)
    write_optimize_csv(csv_path, outcome)

    loaded = load_selected(selected_path)
    chains = chains_for_steps(models, selected=loaded)
    assert chains["plan"][0] == "m2"
    assert chains["decompose"][0] == "m0"
    assert len(chains["plan"]) == len(models)

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert sum(r["selected"] == "True" for r in rows) == 1


def test_optimizer_upgrades_lightweight_step_when_draft_alone_is_short() -> None:
    models = [_model("cheap", 0.05, 0.10), _model("mid", 0.20, 0.60), _model("strong", 1.00, 3.00)]
    scenarios = _scenarios(4, 0)

    async def fake_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        # Needs strong draft AND at least mid on decompose to clear 0.8 (models JSON formatting failure on cheap).
        q = 0.85 if steps["plan"] == "strong" and steps["decompose"] != "cheap" else (0.78 if steps["plan"] == "strong" else 0.5)
        return TrialResult(stage, dict(steps), q, q, 0.0, 0.01, 100, 200, len(subset), 0.04, q >= 0.8)

    outcome = asyncio.run(
        optimize_models(
            models=models,
            judge=models[-1],
            scenarios=scenarios,
            min_quality=0.8,
            budget_usd=5.0,
            evaluate_fn=fake_eval,
            sample_size=0,
        )
    )
    assert outcome.met_min_quality is True
    assert outcome.selected_steps == {"decompose": "mid", "plan": "strong", "verify": "cheap"}


def test_optimizer_stops_cleanly_on_budget_exceeded_and_picks_best_so_far() -> None:
    models = [_model("m0", 0.10, 0.20), _model("m1", 0.50, 1.00), _model("m2", 2.00, 6.00)]
    scenarios = _scenarios(4, 0)
    calls = 0

    async def fake_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise BudgetExceeded("cap reached")
        return TrialResult(stage, dict(steps), 0.65, 0.65, 0.0, 0.02, 100, 200, len(subset), 0.08, False)

    outcome = asyncio.run(
        optimize_models(
            models=models,
            judge=models[-1],
            scenarios=scenarios,
            min_quality=0.8,
            budget_usd=0.10,
            evaluate_fn=fake_eval,
            sample_size=0,
        )
    )
    assert outcome.budget_exhausted is True
    assert outcome.met_min_quality is False
    assert outcome.selected_steps == {"decompose": "m0", "plan": "m0", "verify": "m0"}


def test_optimizer_enforces_hard_budget_across_real_gateway_and_judge(tmp_path: pathlib.Path) -> None:
    """End-to-end check with real Gateway, CostMeter, Planner, and evaluate_end_to_end."""
    from compliance_planner.index import Chunk

    manifest = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml")

    class TinyIndex:
        def search(self, _q, _allowed, k=6):
            return [
                Chunk("c1", "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf", 2, "2", "exact quote in source")
            ]

        def embed_query(self, _t):
            return [0.0]

        def nearest_in_doc(self, _d, _qv, k=1):
            return []

    class FakeLLM:
        async def complete(self, cfg, system, user, max_tokens=2048):
            if "search queries" in system:
                txt = '{"queries": ["algo registration"]}'
            elif "compliance planner" in system:
                txt = '{"plan": [{"step": "Register algo", "why": "Rule", "citations": [{"source": "S1", "quote": "exact quote in source"}]}], "not_allowed": [], "open_questions": []}'
            elif "grade an answer" in system:
                txt = '{"results": [{"id": 1, "covered": true}]}'
            else:
                txt = '{"results": [{"id": 1, "supported": true}]}'
            in_tok, out_tok = 500, 200
            return LLMResponse(txt, in_tok, out_tok, cfg.id, cfg.cost_usd(in_tok, out_tok), 1)

    cheap = _model("cheap", 1.0, 1.0)
    pricey = _model("pricey", 200.0, 200.0)
    judge = _model("judge", 1.0, 1.0)

    # Budget is enough for `cheap` (~$0.004/scenario), not enough for `pricey` (~$0.42/scenario).
    outcome = asyncio.run(
        optimize_models(
            models=[cheap, pricey],
            judge=judge,
            scenarios=_scenarios(2, 0),
            min_quality=0.8,
            budget_usd=0.05,
            index=TinyIndex(),  # type: ignore[arg-type]
            manifest=manifest,
            llm=FakeLLM(),  # type: ignore[arg-type]
            sample_size=0,
            concurrency=2,
        )
    )
    assert outcome.total_search_cost_usd <= 0.05
    assert outcome.met_min_quality is True
    assert outcome.selected_steps == {s: "cheap" for s in STEPS}

    # Verify tiny budget raises clean BudgetExceeded stop rather than overspending.
    tight = asyncio.run(
        optimize_models(
            models=[pricey],
            judge=judge,
            scenarios=_scenarios(2, 0),
            min_quality=0.8,
            budget_usd=0.01,
            index=TinyIndex(),  # type: ignore[arg-type]
            manifest=manifest,
            llm=FakeLLM(),  # type: ignore[arg-type]
            sample_size=0,
            concurrency=2,
        )
    )
    assert tight.budget_exhausted is True
    assert tight.total_search_cost_usd <= 0.01


def test_optimizer_escalates_on_full_eval_when_pilot_winner_drops_below_bar() -> None:
    models = [_model("m0", 0.05, 0.10), _model("m1", 0.20, 0.60), _model("m2", 0.60, 1.80)]
    scenarios = _scenarios(6, 2)

    async def fake_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        # m1 passes pilot (0.82) but slips on full set (0.76); m2 hits 0.85 on full set.
        if steps["plan"] == "m0":
            q = 0.50
        elif steps["plan"] == "m1":
            q = 0.82 if stage == "pilot" else 0.76
        else:
            q = 0.85
        return TrialResult(stage, dict(steps), q, q, 0.0, 0.01, 100, 200, len(subset), 0.05, q >= 0.8)

    outcome = asyncio.run(
        optimize_models(
            models=models,
            judge=models[-1],
            scenarios=scenarios,
            min_quality=0.8,
            budget_usd=5.0,
            evaluate_fn=fake_eval,
            sample_size=4,
        )
    )
    assert outcome.met_min_quality is True
    assert outcome.winner is not None and outcome.winner.stage == "full"
    assert outcome.selected_steps["plan"] == "m2"


def test_pilot_only_pass_is_never_reported_as_meeting_the_bar() -> None:
    models = [_model("m0", 0.05, 0.10), _model("m1", 0.20, 0.60), _model("m2", 0.60, 1.80)]
    scenarios = _scenarios(6, 2)

    async def fake_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        # every plan model passes the pilot, none holds up on the full set
        q = 0.82 if stage == "pilot" else 0.70
        return TrialResult(stage, dict(steps), q, q, 0.0, 0.01, 100, 200, len(subset), 0.05, q >= 0.8)

    outcome = asyncio.run(
        optimize_models(
            models=models, judge=models[-1], scenarios=scenarios, min_quality=0.8,
            budget_usd=5.0, evaluate_fn=fake_eval, sample_size=4,
        )
    )
    assert outcome.met_min_quality is False
    assert outcome.winner is not None and outcome.winner.stage == "full"


def test_budget_out_before_full_confirmation_is_marked_unmet() -> None:
    models = [_model("m0", 0.05, 0.10), _model("m1", 0.20, 0.60)]
    scenarios = _scenarios(6, 2)

    async def fake_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        if stage == "full":
            raise BudgetExceeded("search budget spent")
        return TrialResult(stage, dict(steps), 0.9, 0.9, 0.0, 0.01, 100, 200, len(subset), 0.05, True)

    outcome = asyncio.run(
        optimize_models(
            models=models, judge=models[-1], scenarios=scenarios, min_quality=0.8,
            budget_usd=5.0, evaluate_fn=fake_eval, sample_size=4,
        )
    )
    assert outcome.budget_exhausted is True
    assert outcome.winner is not None and outcome.winner.stage == "pilot"
    assert outcome.met_min_quality is False


def test_selected_yaml_records_the_judge(tmp_path: pathlib.Path) -> None:
    import yaml

    from compliance_planner.optimize import OptimizeOutcome

    w = TrialResult("full", {"decompose": "a", "plan": "b", "verify": "a"}, 0.85, 0.85, 0.0, 0.01, 1, 2, 29, 0.3, True)
    outcome = OptimizeOutcome(
        selected_steps=dict(w.steps), fallbacks={s: [] for s in STEPS}, winner=w, met_min_quality=True,
        total_search_cost_usd=0.3, budget_exhausted=False, trials=[w],
    )
    path = tmp_path / "selected.yaml"
    write_selected_yaml(path, outcome, 0.8, judge_model="grader")
    assert yaml.safe_load(path.read_text())["metrics"]["judge_model"] == "grader"
