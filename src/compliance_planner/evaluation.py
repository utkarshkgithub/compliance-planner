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
    must_not_include: tuple[str, ...]  # statements a correct answer must not make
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
                must_not_include=tuple(r.get("must_not_include", [])),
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
JUDGE_COVERAGE_SYSTEM = """You grade an answer from a compliance assistant against numbered statements.
For each numbered statement, decide whether the answer states it: the same meaning is enough, the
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

        # key points and forbidden statements (judge, one call): statements 1..k are the key
        # points, k+1.. the statements a correct answer must not make.
        statements = [k["point"] for k in s.key_points] + list(s.must_not_include)
        st_text = "\n".join(f"{i}. {t}" for i, t in enumerate(statements, start=1))
        verdicts, judge_cost = await _judge(
            llm, judge, JUDGE_COVERAGE_SYSTEM, f"ANSWER:\n{_render_answer(r)}\n\nSTATEMENTS:\n{st_text}", len(statements), "covered"
        )
        covered, violated = verdicts[: len(s.key_points)], verdicts[len(s.key_points) :]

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
        moved_claims = sum(1 for d in result.dropped if d["kind"] == "moved_to_open_questions")
        cited = {(c.document, c.page) for p in r.plan for c in p.citations} | {
            (c.document, c.page) for n in r.not_allowed for c in n.citations
        }
        stale = sorted({d for d, _ in cited if d in s.must_not_rely_on or not manifest.in_force(d)})
        hits = _gold_hits(s.citations, cited)
        row = {
            "id": s.id,
            "tags": list(s.tags),
            "key_point_coverage": sum(covered) / len(covered),
            # accuracy: covered key points, minus one for every forbidden statement the answer makes
            "accuracy": max(0.0, (sum(covered) - sum(violated)) / len(covered)),
            "key_points_missed": [k["point"] for k, ok in zip(s.key_points, covered) if not ok],
            "forbidden_stated": [t for t, bad in zip(s.must_not_include, violated) if bad],
            "citation_recall": sum(hits) / len(hits) if hits else None,
            "draft_claims": len(claims) + dropped_claims + moved_claims,
            "dropped_claims": dropped_claims,
            "moved_claims": moved_claims,
            "label_repairs": sum(1 for d in result.dropped if d["kind"] == "label_repaired"),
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
    accuracy = statistics.mean(r["accuracy"] for r in rows)
    halluc = sum(r["unsupported_final_claims"] for r in rows) / final if final else 0.0
    tuned = [r for r in rows if "holdout" not in r["tags"]]
    held = [r for r in rows if "holdout" in r["tags"]]
    summary = {
        "scenarios": len(rows),
        # quality = accuracy x (1 - hallucination rate): one number for comparing runs / model choices
        "quality": round(accuracy * (1 - halluc), 3),
        "accuracy_pct": _pct([r["accuracy"] for r in rows]),
        "accuracy_tuning_set_pct": _pct([r["accuracy"] for r in tuned]),
        "accuracy_holdout_pct": _pct([r["accuracy"] for r in held]),
        "key_point_coverage_pct": _pct([r["key_point_coverage"] for r in rows]),
        "forbidden_statements_made": sum(len(r["forbidden_stated"]) for r in rows),
        "hallucination_rate_pct": round(100 * halluc, 1) if final else None,
        "pre_verification_unsupported_pct": round(
            100
            * (
                sum(r["dropped_claims"] for r in rows)
                + sum(r["moved_claims"] for r in rows)
                + sum(r["unsupported_final_claims"] for r in rows)
            )
            / draft,
            1,
        )
        if draft
        else None,
        "claims_moved_to_open_questions": sum(r["moved_claims"] for r in rows),
        "label_repairs": sum(r["label_repairs"] for r in rows),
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


# ---- response cache --------------------------------------------------------------------------------
async def evaluate_cache(planner: Planner, scenarios: list[Scenario], burst: Scenario, concurrency: int, max_cost_usd: float) -> dict:
    """Real pipeline runs: cold pass, warm pass (repeats), and a burst of identical concurrent requests."""
    import asyncio
    import time

    def row(s: Scenario, r: PlanResult) -> dict:
        u = r.response.usage
        return {"id": s.id, "cached": r.cached, "cost_usd": u.cost_usd, "model_calls": len(u.models), "latency_ms": u.latency_ms}

    cold = [row(s, await planner.run(s.scenario, max_cost_usd)) for s in scenarios]
    warm = [row(s, await planner.run(s.scenario, max_cost_usd)) for s in scenarios]

    started = time.perf_counter()
    results = await asyncio.gather(*(planner.run(burst.scenario, max_cost_usd) for _ in range(concurrency)))
    wall_ms = int((time.perf_counter() - started) * 1000)
    burst_rows = [row(burst, r) for r in results]

    def total(rows: list[dict], key: str) -> float:
        return round(sum(r[key] for r in rows), 6)

    return {
        "summary": {
            "cold": {"requests": len(cold), "cost_usd": total(cold, "cost_usd"), "model_calls": total(cold, "model_calls"),
                     "latency_p50_ms": _percentile([r["latency_ms"] for r in cold], 0.5)},
            "warm": {"requests": len(warm), "hits": sum(r["cached"] for r in warm), "cost_usd": total(warm, "cost_usd"),
                     "model_calls": total(warm, "model_calls"), "latency_p50_ms": _percentile([r["latency_ms"] for r in warm], 0.5)},
            "burst": {"concurrent_identical_requests": concurrency, "pipeline_runs": sum(not r["cached"] for r in burst_rows),
                      "model_calls": total(burst_rows, "model_calls"), "cost_usd": total(burst_rows, "cost_usd"), "wall_ms": wall_ms},
        },
        "rows": cold + warm + burst_rows,
    }
