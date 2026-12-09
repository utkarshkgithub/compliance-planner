"""Benchmark over eval/scenarios.jsonl.

Two levels, so that cheap changes can be measured cheaply:

* retrieval  - did the sources handed to the model contain the gold (document, page) pairs?
               Decomposition queries are cached per scenario, so retrieval variants (chunking,
               k, fusion) are compared on identical queries and need no generation calls.
* end-to-end - full pipeline, then an LLM judge grades key-point coverage and whether each
               surviving citation supports its claim.
"""

from dataclasses import dataclass
import datetime as dt
import json
import pathlib
import statistics

from pydantic import BaseModel

from compliance_planner.index import Chunk
from compliance_planner.llm import LLMClient, ModelConfig, extract_json_object
from compliance_planner.pipeline import Planner, PlanResult
from compliance_planner.precedence import Manifest
from compliance_planner.schemas import PlanResponse


@dataclass(frozen=True)
class GoldCitation:
    document: str
    pages: tuple[int, ...]


@dataclass(frozen=True)
class Scenario:
    id: str
    scenario: str
    tags: tuple[str, ...]
    key_points: tuple[dict, ...]
    citations: tuple[GoldCitation, ...]
    must_not_rely_on: tuple[str, ...]
    expect_not_allowed: bool
    expect_open_question: bool


def load_scenarios(path: pathlib.Path, ids: set[str] | None = None) -> list[Scenario]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if ids and r["id"] not in ids:
            continue
        out.append(
            Scenario(
                id=r["id"],
                scenario=r["scenario"],
                tags=tuple(r["tags"]),
                key_points=tuple(r["key_points"]),
                citations=tuple(GoldCitation(c["document"], tuple(c["pages"])) for c in r["citations"]),
                must_not_rely_on=tuple(r.get("must_not_rely_on", [])),
                expect_not_allowed=r["expect_not_allowed"],
                expect_open_question=r["expect_open_question"],
            )
        )
    return out


def _gold_hits(gold: tuple[GoldCitation, ...], found: set[tuple[str, int]]) -> list[bool]:
    return [any((g.document, p) in found for p in g.pages) for g in gold]


def _pct(values: list[float]) -> float | None:
    return round(100 * statistics.mean(values), 1) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


# ---- retrieval ----------------------------------------------------------------------------------
async def queries_for(planner: Planner, scenarios: list[Scenario], cache_path: pathlib.Path) -> dict[str, list[str]]:
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    for s in scenarios:
        if cache.get(s.id, {}).get("scenario") != s.scenario:
            cache[s.id] = {"scenario": s.scenario, "queries": await planner.decompose(s.scenario)}
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False))
    return {s.id: cache[s.id]["queries"] for s in scenarios}


def evaluate_retrieval(planner: Planner, scenarios: list[Scenario], queries: dict[str, list[str]]) -> dict:
    rows = []
    for s in scenarios:
        sources: list[Chunk] = planner.retrieve(queries[s.id])
        found = {(c.doc, c.page) for c in sources}
        hits = _gold_hits(s.citations, found)
        rows.append(
            {
                "id": s.id,
                "gold_recall": sum(hits) / len(hits) if hits else None,
                "missed": [g.document for g, h in zip(s.citations, hits) if not h],
                "sources": len(sources),
                "source_chars": sum(len(c.text) for c in sources),
            }
        )
    scored = [r["gold_recall"] for r in rows if r["gold_recall"] is not None]
    summary = {
        "source_recall_pct": _pct(scored),
        "scenarios_full_recall": sum(1 for v in scored if v == 1.0),
        "scenarios_scored": len(scored),
        "avg_sources": round(statistics.mean(r["sources"] for r in rows), 1),
        "avg_source_chars": int(statistics.mean(r["source_chars"] for r in rows)),
    }
    return {"summary": summary, "rows": rows}


# ---- end to end ---------------------------------------------------------------------------------
JUDGE_COVERAGE_SYSTEM = """You grade an answer from a compliance assistant against expected key points.
For each numbered key point, decide whether the answer states it: the same meaning is enough, the
wording may differ; a vague, partial or contradicting statement does not count.
Return only JSON: {"results": [{"id": 1, "covered": true}, ...]}"""

JUDGE_SUPPORT_SYSTEM = """You check citations. For each numbered claim you get the claim and the exact
text quoted from the cited document. Decide whether the quoted text supports the claim: it must state
it or directly imply it. Related-but-different content does not count.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""


class _Verdicts(BaseModel):
    results: list[dict]


def _render_answer(r: PlanResponse) -> str:
    lines = ["PLAN:"]
    lines += [f"- {p.step} (why: {p.why})" for p in r.plan] or ["- (none)"]
    lines.append("NOT ALLOWED:")
    lines += [f"- {n.what} -> alternative: {n.alternative}" for n in r.not_allowed] or ["- (none)"]
    lines.append("OPEN QUESTIONS:")
    lines += [f"- {q.question} ({q.why_unclear})" for q in r.open_questions] or ["- (none)"]
    return "\n".join(lines)


async def _judge(llm: LLMClient, judge: ModelConfig, system: str, user: str, n: int, key: str) -> tuple[list[bool], float]:
    for _ in range(2):
        resp = await llm.complete(judge, system, user, max_tokens=4096)
        try:
            verdicts = {int(v["id"]): bool(v[key]) for v in _Verdicts.model_validate(extract_json_object(resp.text)).results}
            if all(i in verdicts for i in range(1, n + 1)):
                return [verdicts[i] for i in range(1, n + 1)], resp.cost_usd
        except (ValueError, KeyError, TypeError):
            pass
    raise RuntimeError(f"judge {judge.id} did not return a verdict for all {n} items")


async def evaluate_end_to_end(
    planner: Planner,
    llm: LLMClient,
    judge: ModelConfig,
    manifest: Manifest,
    scenarios: list[Scenario],
    max_cost_usd: float,
    on_row=None,
) -> dict:
    rows = []
    for s in scenarios:
        result: PlanResult = await planner.run(s.scenario, max_cost_usd)
        r = result.response

        # key points (judge)
        kp_text = "\n".join(f"{i}. {k['point']}" for i, k in enumerate(s.key_points, start=1))
        covered, judge_cost = await _judge(
            llm, judge, JUDGE_COVERAGE_SYSTEM, f"ANSWER:\n{_render_answer(r)}\n\nKEY POINTS:\n{kp_text}", len(s.key_points), "covered"
        )

        # support of every surviving claim (judge)
        claims = [(p.step, p.citations) for p in r.plan] + [(f"{n.what} (not allowed)", n.citations) for n in r.not_allowed]
        supported: list[bool] = []
        if claims:
            claim_text = "\n\n".join(
                f"{i}. CLAIM: {text}\n   QUOTED: " + " | ".join(f'"{c.quote}"' for c in cits)
                for i, (text, cits) in enumerate(claims, start=1)
            )
            supported, cost2 = await _judge(llm, judge, JUDGE_SUPPORT_SYSTEM, claim_text, len(claims), "supported")
            judge_cost += cost2

        dropped_claims = sum(1 for d in result.dropped if d["kind"] in {"plan_step", "not_allowed"})
        cited = {(c.document, c.page) for p in r.plan for c in p.citations} | {
            (c.document, c.page) for n in r.not_allowed for c in n.citations
        }
        stale = sorted({d for d, _ in cited if d in s.must_not_rely_on or not manifest.in_force(d)})
        hits = _gold_hits(s.citations, cited)
        row = {
            "id": s.id,
            "tags": list(s.tags),
            "key_point_coverage": sum(covered) / len(covered),
            "key_points_missed": [k["point"] for k, ok in zip(s.key_points, covered) if not ok],
            "citation_recall": sum(hits) / len(hits) if hits else None,
            "draft_claims": len(claims) + dropped_claims,
            "dropped_claims": dropped_claims,
            "final_claims": len(claims),
            "unsupported_final_claims": sum(1 for ok in supported if not ok),
            "not_allowed_detected": bool(r.not_allowed) if s.expect_not_allowed else None,
            "open_question_detected": bool(r.open_questions) if s.expect_open_question else None,
            "stale_citations": stale,
            "cost_usd": r.usage.cost_usd,
            "judge_cost_usd": judge_cost,
            "input_tokens": r.usage.input_tokens,
            "output_tokens": r.usage.output_tokens,
            "latency_ms": r.usage.latency_ms,
            "answer": r.model_dump(),
            "dropped": result.dropped,
        }
        rows.append(row)
        if on_row:
            on_row(row)

    draft = sum(r["draft_claims"] for r in rows)
    final = sum(r["final_claims"] for r in rows)
    lat = [r["latency_ms"] / 1000 for r in rows]
    summary = {
        "scenarios": len(rows),
        "accuracy_pct": _pct([r["key_point_coverage"] for r in rows]),
        "hallucination_rate_pct": round(100 * sum(r["unsupported_final_claims"] for r in rows) / final, 1) if final else None,
        "pre_verification_unsupported_pct": round(
            100 * (sum(r["dropped_claims"] for r in rows) + sum(r["unsupported_final_claims"] for r in rows)) / draft, 1
        )
        if draft
        else None,
        "citation_recall_pct": _pct([r["citation_recall"] for r in rows if r["citation_recall"] is not None]),
        "not_allowed_detection_pct": _pct([r["not_allowed_detected"] for r in rows if r["not_allowed_detected"] is not None]),
        "open_question_detection_pct": _pct([r["open_question_detected"] for r in rows if r["open_question_detected"] is not None]),
        "stale_citation_scenarios": sum(1 for r in rows if r["stale_citations"]),
        "cost_per_answer_usd": round(statistics.mean(r["cost_usd"] for r in rows), 6),
        "avg_input_tokens": int(statistics.mean(r["input_tokens"] for r in rows)),
        "avg_output_tokens": int(statistics.mean(r["output_tokens"] for r in rows)),
        "latency_p50_s": round(_percentile(lat, 0.5), 1),
        "latency_p95_s": round(_percentile(lat, 0.95), 1),
    }
    return {"summary": summary, "rows": rows}


def run_dir(root: pathlib.Path, label: str) -> pathlib.Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = root / f"{stamp}-{label}"
    d.mkdir(parents=True, exist_ok=True)
    return d
