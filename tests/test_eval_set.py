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
