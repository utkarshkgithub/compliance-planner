import pathlib

from compliance_planner.evaluation import GoldCitation, _gold_hits, load_scenarios
from compliance_planner.precedence import load_manifest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCENARIOS = load_scenarios(ROOT / "eval" / "scenarios.jsonl")
MANIFEST = load_manifest(ROOT / "documents" / "manifest.yaml")


def test_eval_set_meets_assignment_minimums() -> None:
    def count(tag: str) -> int:
        return sum(tag in s.tags for s in SCENARIOS)

    assert len(SCENARIOS) >= 20
    assert count("not_allowed") >= 3 and count("unsettled") >= 3 and count("amended") >= 2
    assert len({s.id for s in SCENARIOS}) == len(SCENARIOS)


def test_gold_citations_point_at_in_force_documents() -> None:
    for s in SCENARIOS:
        for c in s.citations:
            assert c.document in MANIFEST, (s.id, c.document)
            assert MANIFEST.in_force(c.document), (s.id, c.document)
            assert c.pages and all(p >= 1 for p in c.pages), (s.id, c.document)
        assert s.key_points


def test_gold_hit_matches_any_listed_page() -> None:
    gold = (GoldCitation("a.pdf", (2, 3)), GoldCitation("b.pdf", (9,)))
    assert _gold_hits(gold, {("a.pdf", 3)}) == [True, False]


def test_holdout_scenarios_exist_and_forbidden_statements_are_nonempty() -> None:
    assert sum("holdout" in s.tags for s in SCENARIOS) >= 4
    assert all(t.strip() for s in SCENARIOS for t in s.must_not_include)


def test_max_in_window_counts_the_busiest_minute() -> None:
    from compliance_planner.evaluation import max_in_window

    assert max_in_window([0, 10, 59.9, 60, 61, 200]) == 4  # 10, 59.9, 60 and 61 fall within 60 s
    assert max_in_window([]) == 0


def test_failed_scenario_is_scored_zero_not_fatal():
    import asyncio

    from compliance_planner import evaluation as ev

    class Boom:
        async def run(self, scenario, max_cost_usd):
            raise RuntimeError("deadline")

    scenarios = load_scenarios(pathlib.Path("eval/scenarios.jsonl"), {"s01", "s19"})
    report = asyncio.run(ev.evaluate_end_to_end(Boom(), None, None, None, scenarios, 0.1))
    assert report["summary"]["failed"] == ["s01", "s19"]
    assert report["summary"]["accuracy_pct"] == 0
    assert all(r["error"] == "RuntimeError: deadline" for r in report["rows"])


def test_resume_skips_finished_scenarios():
    import asyncio

    from compliance_planner import evaluation as ev

    asked = []

    class Boom:
        async def run(self, scenario, max_cost_usd):
            asked.append(scenario)
            raise RuntimeError("deadline")

    scenarios = load_scenarios(pathlib.Path("eval/scenarios.jsonl"), {"s01", "s19"})
    s01 = next(s for s in scenarios if s.id == "s01")
    kept = ev._failed_row(s01, RuntimeError("earlier"))
    report = asyncio.run(ev.evaluate_end_to_end(Boom(), None, None, None, scenarios, 0.1, done_rows=[kept]))
    assert len(asked) == 1 and asked[0] != s01.scenario  # only s19 ran
    assert [r["id"] for r in report["rows"]] == ["s01", "s19"]


def test_key_point_evidence_points_at_in_force_documents() -> None:
    with_evidence = 0
    for s in SCENARIOS:
        for k in s.key_points:
            for e in k.get("evidence", []):
                assert e["document"] in MANIFEST and MANIFEST.in_force(e["document"]), (s.id, e)
                assert e["page"] >= 1 and len(e["phrase"]) >= 12, (s.id, e)
            with_evidence += bool(k.get("evidence"))
            if k.get("section") == "open_questions":
                assert not k.get("evidence"), (s.id, k["point"])  # a point the documents do not state has no evidence
    assert with_evidence >= 80


def test_evidence_hits_needs_the_phrase_on_the_right_page() -> None:
    from compliance_planner.evaluation import Scenario, evidence_hits
    from compliance_planner.index import Chunk

    s = Scenario(
        id="x", scenario="q", tags=(), citations=(), must_not_rely_on=(), must_not_include=(),
        expect_not_allowed=False, expect_open_question=False,
        key_points=(
            {"point": "limit", "evidence": [{"document": "a.pdf", "page": 3, "phrase": "not exceeding 10 orders per second"}]},
            {"point": "either", "evidence": [{"document": "a.pdf", "page": 9, "phrase": "must be empanelled with exchanges"},
                                             {"document": "b.pdf", "page": 1, "phrase": "shall be empaneled with Exchanges"}]},
            {"point": "not in the documents"},
        ),
    )
    right = Chunk(id="a:p3:c0", doc="a.pdf", page=3, section="2", text="TOPS is initially set at not exceeding 10 orders\nper second per exchange.")
    wrong_page = Chunk(id="a:p4:c0", doc="a.pdf", page=4, section="2", text="not exceeding 10 orders per second")
    other = Chunk(id="b:p1:c0", doc="b.pdf", page=1, section="1", text="Algo providers shall be empaneled with Exchanges.")
    assert evidence_hits(s, [right, other]) == [True, True, None]
    assert evidence_hits(s, [wrong_page]) == [False, False, None]


def test_boilerplate_open_questions_are_recognised() -> None:
    from compliance_planner.evaluation import is_boilerplate_open_question
    from compliance_planner.schemas import OpenQuestion

    assert is_boilerplate_open_question(OpenQuestion(question="Does this apply: register the algo?", why_unclear="The text cited for it does not clearly state it."))
    assert is_boilerplate_open_question(OpenQuestion(question="What fee applies?", why_unclear="unclear"))
    assert not is_boilerplate_open_question(
        OpenQuestion(question="What happens if the 3-month ISO deadline is missed?",
                     why_unclear="The corrigendum sets the deadline but states no consequence for missing it.")
    )


def test_eval_summary_refuses_runs_that_are_not_comparable(tmp_path) -> None:
    import json

    import pytest

    from compliance_planner import eval_summary

    def run(name: str, sha: str, quality: float) -> pathlib.Path:
        d = tmp_path / name
        d.mkdir()
        summary = {
            "scenarios_sha256": sha, "judge_model": "j", "models_by_step": {"plan": ["m", "n"]}, "rerank": {"max_sources": 18, "model": None},
            "end_to_end": {"scenarios": 1, "failed": [], "quality_unrounded": quality, "accuracy_pct": 100 * quality,
                           "cost_per_answer_usd": 0.01, "cost_by_step_usd": {"plan": 0.009}},
        }
        (d / "summary.json").write_text(json.dumps(summary))
        row = {"id": "s01", "key_points_missed": ["p"] if quality < 0.8 else [], "missed_evidence_not_retrieved": [], "settled_raised_as_open": []}
        (d / "end_to_end_rows.jsonl").write_text(json.dumps(row))
        return d

    a, b, c = run("a", "sha1", 0.9), run("b", "sha1", 0.7), run("c", "sha2", 0.9)
    report = eval_summary.summarize_runs([a, b])
    assert report["metrics"]["Quality"] == {"mean": 0.8, "min": 0.7, "max": 0.9, "runs": [0.9, 0.7]}
    assert report["key_points_missed"] == [{"id": "s01", "point": "p", "runs_missed": 1, "runs_not_retrieved": 0}]
    assert "Quality | 0.8" in eval_summary.render(report, min_missed=1)
    with pytest.raises(eval_summary.NotComparable, match="scenarios_sha256"):
        eval_summary.summarize_runs([a, c])


def test_prompts_do_not_contain_eval_answers() -> None:
    """The model prompts must not carry facts from the eval set (numbers, codes or phrasing of answers)."""
    import json
    import re

    from compliance_planner import pipeline

    gold: list[str] = []
    for line in pathlib.Path("eval/scenarios.jsonl").read_text().splitlines():
        s = json.loads(line)
        for k in s["key_points"]:
            gold.append(k["point"])
            gold.extend(e["phrase"] for e in k.get("evidence", []))
        gold.extend(s.get("forbidden_statements", []))

    def words(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def grams(text: str, n: int = 5) -> set[tuple[str, ...]]:
        w = words(text)
        return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}

    gold_grams = set().union(*(grams(g) for g in gold))
    # Numbers with two or more digits (thresholds, fees, dates, circular ids, codes) from the answers.
    gold_numbers = {n for g in gold for n in re.findall(r"\d[\d,.]*\d", g)}
    prompts = {name: value for name, value in vars(pipeline).items() if name.endswith("_SYSTEM") and isinstance(value, str)}
    assert prompts, "no prompts found"
    for name, text in prompts.items():
        shared = grams(text) & gold_grams
        assert not shared, f"{name} shares answer wording with the eval set: {sorted(shared)[:5]}"
        numbers = set(re.findall(r"\d[\d,.]*\d", text)) & gold_numbers
        assert not numbers, f"{name} contains numbers from the eval answers: {sorted(numbers)}"


def test_eval_csv_has_one_row_per_scenario_per_run(tmp_path) -> None:
    import csv

    from compliance_planner import eval_summary

    rows = [
        {"id": "s01", "tags": ["plan"], "accuracy": 1.0, "key_point_coverage": 1.0, "key_points_missed": [],
         "forbidden_stated": [], "final_claims": 10, "unsupported_final_claims": 0, "citation_recall": 1.0,
         "open_questions": 2, "settled_raised_as_open": [], "cost_usd": 0.02, "latency_ms": 61500},
        {"id": "s02", "tags": ["plan"], "accuracy": 0.0, "key_point_coverage": 0.0, "key_points_missed": ["a", "b"],
         "forbidden_stated": ["x"], "error": "LLMTimeout"},
    ]
    out = tmp_path / "eval.csv"
    eval_summary.write_csv([("run-a", rows), ("run-b", rows[:1])], out)
    got = list(csv.DictReader(out.open()))
    assert [(r["run"], r["id"]) for r in got] == [("run-a", "s01"), ("run-a", "s02"), ("run-b", "s01")]
    assert got[0]["latency_s"] == "61.5" and got[1]["key_points_missed"] == "2" and got[1]["error"] == "LLMTimeout"
