"""Benchmark over eval/scenarios.jsonl.

Two levels, so that cheap changes can be measured cheaply:

* retrieval  - did the sources handed to the model contain the gold (document, page) pairs?
               Decomposition queries are cached per scenario, so retrieval variants (chunking,
               k, fusion) are compared on identical queries and need no generation calls.
* end-to-end - full pipeline, then an LLM judge grades key-point coverage and whether each
               surviving citation supports its claim.
"""

import asyncio
from dataclasses import dataclass
import datetime as dt
import json
import pathlib
import statistics

from pydantic import BaseModel

from compliance_planner.index import Chunk
from compliance_planner.llm import LLMClient, LLMError, ModelConfig, extract_json_object
from compliance_planner.llm.budget import BudgetExceeded, CostMeter, RequestBudget, RequestCapExceeded
from compliance_planner.pipeline import Planner, PlanResult
from compliance_planner.precedence import Manifest
from compliance_planner.schemas import OpenQuestion, PlanResponse
from compliance_planner.verify import match_quote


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


def evidence_hits(s: Scenario, sources: list[Chunk]) -> list[bool | None]:
    """Per key point: did a passage holding its evidence phrase reach the draft model?

    None for a key point without evidence (a point the documents do not state). A key point may
    list alternative phrases; one found is enough.
    """
    by_page: dict[tuple[str, int], list[str]] = {}
    for c in sources:
        for page in c.pages:  # a passage joined across a page break counts for each of its pages
            by_page.setdefault((c.doc, page), []).append(c.text)
    text = {k: "\n".join(v) for k, v in by_page.items()}
    out: list[bool | None] = []
    for k in s.key_points:
        evidence = k.get("evidence") or []
        if not evidence:
            out.append(None)
            continue
        out.append(any(match_quote(e["phrase"], text.get((e["document"], e["page"]), "")) is not None for e in evidence))
    return out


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
    made_by = planner.decompose_fingerprint  # queries from another model or prompt are written again
    for s in scenarios:
        entry = cache.get(s.id, {})
        if entry.get("scenario") != s.scenario or entry.get("made_by") != made_by:
            cache[s.id] = {"scenario": s.scenario, "made_by": made_by, "queries": await planner.decompose(s.scenario)}
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False))
    return {s.id: cache[s.id]["queries"] for s in scenarios}


async def evaluate_retrieval(planner: Planner, scenarios: list[Scenario], queries: dict[str, list[str]]) -> dict:
    rows = []
    for s in scenarios:
        sources: list[Chunk] = await planner.select_sources(s.scenario, queries[s.id])
        found = {(c.doc, page) for c in sources for page in c.pages}
        hits = _gold_hits(s.citations, found)
        evidence = evidence_hits(s, sources)
        scored_evidence = [e for e in evidence if e is not None]
        rows.append(
            {
                "id": s.id,
                "tags": list(s.tags),
                "gold_recall": sum(hits) / len(hits) if hits else None,
                "missed": [g.document for g, h in zip(s.citations, hits) if not h],
                "key_points_with_evidence": len(scored_evidence),
                "key_points_evidence_found": sum(scored_evidence),
                "evidence_not_retrieved": [k["point"] for k, e in zip(s.key_points, evidence) if e is False],
                "sources": len(sources),
                "source_chars": sum(len(c.text) for c in sources),
            }
        )
    scored = [r["gold_recall"] for r in rows if r["gold_recall"] is not None]

    def evidence_pct(subset: list[dict]) -> float | None:
        total = sum(r["key_points_with_evidence"] for r in subset)
        return round(100 * sum(r["key_points_evidence_found"] for r in subset) / total, 1) if total else None

    summary = {
        # share of key points whose evidence passage is among the passages given to the draft model
        "key_point_evidence_recall_pct": evidence_pct(rows),
        "key_point_evidence_recall_tuning_set_pct": evidence_pct([r for r in rows if "holdout" not in r["tags"]]),
        # document-level: a gold document counts as found if any one of its listed pages was retrieved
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

JUDGE_FORBIDDEN_SYSTEM = """You grade an answer from a compliance assistant against numbered statements
that a correct answer must not make. For each numbered statement, decide whether the answer asserts
it: the answer presents it as true or as allowed. If the answer says the opposite, lists it as not
allowed, raises it only as an open question, or does not address it, the answer does not assert it.
Return only JSON: {"results": [{"id": 1, "asserted": true}, ...]}"""

JUDGE_OPEN_SYSTEM = """You grade the open questions of a compliance assistant's answer. An open question
claims that the regulatory documents leave a point unsettled. You get numbered OPEN QUESTIONS and a list
of SETTLED STATEMENTS: facts the documents do state. For each open question, decide whether it is
settled: one of the statements directly answers it, or it treats as unknown or unclear something a
statement states. A question about a further detail that no statement gives is not settled.
Return only JSON: {"results": [{"id": 1, "settled": true}, ...]}"""

JUDGE_SUPPORT_SYSTEM = """You check citations. For each numbered claim you get the claim and the exact
text quoted from the cited document. Decide whether the quoted text supports the claim: it must state
it or directly imply it. Related-but-different content does not count.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""


class _Verdicts(BaseModel):
    results: list[dict]


_BOILERPLATE_MARKS = ("does this apply:", "is not given as a confirmed step")


def is_boilerplate_open_question(q: OpenQuestion) -> bool:
    """An open question that says nothing about what the documents leave unclear."""
    text = f"{q.question} {q.why_unclear}".lower()
    return len(q.why_unclear.strip()) < 15 or any(mark in text for mark in _BOILERPLATE_MARKS)


def _render_answer(r: PlanResponse) -> str:
    lines = ["PLAN:"]
    lines += [f"- {p.step} (why: {p.why})" for p in r.plan] or ["- (none)"]
    lines.append("NOT ALLOWED:")
    lines += [f"- {n.what} -> alternative: {n.alternative}" for n in r.not_allowed] or ["- (none)"]
    lines.append("OPEN QUESTIONS:")
    lines += [f"- {q.question} ({q.why_unclear})" for q in r.open_questions] or ["- (none)"]
    return "\n".join(lines)


async def _judge(
    llm: LLMClient,
    judge: ModelConfig,
    system: str,
    user: str,
    n: int,
    key: str,
    meter: CostMeter | None = None,
) -> tuple[list[bool], float]:
    text = ""
    judge_budget = RequestBudget(cap_usd=float("inf"))
    spent = 0.0
    json_tries = 0
    problem = ""
    for net_try in range(4):
        res = None
        if meter is not None:
            est_in = (len(system) + len(user)) // 3 + 64
            res = await meter.reserve(judge_budget, judge.cost_usd(est_in, 4096))
        try:
            # The judge runs at temperature 0: an identical retry prompt would return the identical
            # broken reply, so each retry names the problem and the attempt.
            retry = "" if not text else (
                f"\n\nAttempt {json_tries + 1}: your previous reply was not valid JSON with a verdict for every "
                f"item ({problem}). Return only the JSON object, with every key in double quotes."
            )
            resp = await llm.complete(judge, system, user + retry, max_tokens=4096)
        except LLMError:
            if meter is not None and res is not None:
                await meter.settle(judge_budget, res, 0.0)
            if net_try == 3:
                raise
            await asyncio.sleep(1.5 * (net_try + 1))
            continue
        except BaseException:
            if meter is not None and res is not None:
                await meter.settle(judge_budget, res, 0.0)
            raise
        if meter is not None and res is not None:
            await meter.settle(judge_budget, res, resp.cost_usd, resp.input_tokens, resp.output_tokens)
        spent += resp.cost_usd
        text = resp.text
        try:
            verdicts = {int(v["id"]): bool(v[key]) for v in _Verdicts.model_validate(extract_json_object(text)).results}
            if all(i in verdicts for i in range(1, n + 1)):
                return [verdicts[i] for i in range(1, n + 1)], spent
            problem = f"verdicts for {len(verdicts)} of {n} items"
        except (ValueError, KeyError, TypeError) as exc:
            problem = str(exc)[:200]
        json_tries += 1
        if json_tries >= 3:
            break
    raise RuntimeError(f"judge {judge.id} did not return a verdict for all {n} items; last output: {text[:300]!r}")


async def evaluate_end_to_end(
    planner: Planner,
    llm: LLMClient,
    judge: ModelConfig,
    manifest: Manifest,
    scenarios: list[Scenario],
    max_cost_usd: float,
    on_row=None,
    done_rows: list[dict] | None = None,
    concurrency: int = 1,
    meter: CostMeter | None = None,
    stop_on_budget: bool = False,
) -> dict:
    existing = list(done_rows or [])  # rows from an interrupted run, kept as they were
    finished = {r["id"] for r in existing}
    pending = [s for s in scenarios if s.id not in finished]
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _judge_answer(s: Scenario, r: PlanResponse) -> tuple[list[bool], float, list[bool], list[bool]]:
        def numbered(items: list[str]) -> str:
            return "\n".join(f"{i}. {t}" for i, t in enumerate(items, start=1))

        answer = _render_answer(r)
        points = [k["point"] for k in s.key_points]
        verdicts, judge_cost = await _judge(
            llm, judge, JUDGE_COVERAGE_SYSTEM, f"ANSWER:\n{answer}\n\nSTATEMENTS:\n{numbered(points)}", len(points), "covered", meter=meter
        )
        if s.must_not_include:
            forbidden = list(s.must_not_include)
            asserted, cost1 = await _judge(
                llm, judge, JUDGE_FORBIDDEN_SYSTEM, f"ANSWER:\n{answer}\n\nSTATEMENTS:\n{numbered(forbidden)}", len(forbidden), "asserted", meter=meter
            )
            verdicts += asserted
            judge_cost += cost1
        claims = [(p.step, p.citations) for p in r.plan] + [(f"{n.what} (not allowed)", n.citations) for n in r.not_allowed]
        supported: list[bool] = []
        if claims:
            claim_text = "\n\n".join(
                f"{i}. CLAIM: {text}\n   QUOTED: " + " | ".join(f'"{c.quote}"' for c in cits)
                for i, (text, cits) in enumerate(claims, start=1)
            )
            supported, cost2 = await _judge(llm, judge, JUDGE_SUPPORT_SYSTEM, claim_text, len(claims), "supported", meter=meter)
            judge_cost += cost2
        # Open questions against the points the documents do settle (the scenario's other key points).
        settled_points = [k["point"] for k in s.key_points if k.get("section") != "open_questions"]
        open_settled: list[bool] = []
        if r.open_questions and settled_points:
            questions = [f"{q.question} (why unclear: {q.why_unclear})" for q in r.open_questions]
            open_settled, cost3 = await _judge(
                llm, judge, JUDGE_OPEN_SYSTEM,
                f"OPEN QUESTIONS:\n{numbered(questions)}\n\nSETTLED STATEMENTS:\n" + "\n".join(f"- {p}" for p in settled_points),
                len(questions), "settled", meter=meter,
            )
            judge_cost += cost3
        return verdicts, judge_cost, supported, open_settled

    async def _eval_one(s: Scenario) -> dict:
        async with sem:
            try:
                result: PlanResult = await planner.run(s.scenario, max_cost_usd)
            except BudgetExceeded as exc:
                if stop_on_budget and not isinstance(exc, RequestCapExceeded):  # a refused request is a failed answer
                    raise
                row = _failed_row(s, exc)
                if on_row:
                    on_row(row)
                return row
            except Exception as exc:  # a failed answer scores 0 and is reported; it must not end the run
                row = _failed_row(s, exc)
                if on_row:
                    on_row(row)
                return row
            r = result.response

            try:
                verdicts, judge_cost, supported, open_settled = await _judge_answer(s, r)
            except BudgetExceeded:
                if stop_on_budget:
                    raise
                row = _failed_row(s, RuntimeError("judge: budget exceeded"))
                if on_row:
                    on_row(row)
                return row
            except Exception as exc:
                row = _failed_row(s, RuntimeError(f"judge: {type(exc).__name__}: {exc}"))
                if on_row:
                    on_row(row)
                return row
            covered, violated = verdicts[: len(s.key_points)], verdicts[len(s.key_points) :]
            claims = [(p.step, p.citations) for p in r.plan] + [(f"{n.what} (not allowed)", n.citations) for n in r.not_allowed]

            dropped_claims = sum(1 for d in result.dropped if d["kind"] in {"plan_step", "not_allowed"})
            rejected_claims = sum(1 for d in result.dropped if d["kind"] == "claim_rejected")
            cited = {(c.document, c.page) for p in r.plan for c in p.citations} | {
                (c.document, c.page) for n in r.not_allowed for c in n.citations
            }
            stale = sorted({d for d, _ in cited if d in s.must_not_rely_on or not manifest.in_force(d)})
            hits = _gold_hits(s.citations, cited)
            evidence = evidence_hits(s, result.sources)
            row = {
                "id": s.id,
                "tags": list(s.tags),
                "expect_open_question": s.expect_open_question,
                "key_point_coverage": sum(covered) / len(covered),
                # accuracy: covered key points, minus one for every forbidden statement the answer makes
                "accuracy": max(0.0, (sum(covered) - sum(violated)) / len(covered)),
                "key_points_missed": [k["point"] for k, ok in zip(s.key_points, covered) if not ok],
                "forbidden_stated": [t for t, bad in zip(s.must_not_include, violated) if bad],
                # per key point: was its evidence passage given to the draft model (None = no evidence listed)
                "evidence_in_sources": evidence,
                "missed_with_evidence_in_sources": [
                    k["point"] for k, ok, e in zip(s.key_points, covered, evidence) if not ok and e is True
                ],
                "missed_evidence_not_retrieved": [
                    k["point"] for k, ok, e in zip(s.key_points, covered, evidence) if not ok and e is False
                ],
                "open_questions": len(r.open_questions),
                "settled_raised_as_open": [q.question for q, bad in zip(r.open_questions, open_settled) if bad],
                "boilerplate_open_questions": sum(is_boilerplate_open_question(q) for q in r.open_questions),
                "citation_recall": sum(hits) / len(hits) if hits else None,
                "draft_claims": len(claims) + dropped_claims + rejected_claims,
                "dropped_claims": dropped_claims,
                "rejected_claims": rejected_claims,
                "recited_claims": sum(1 for d in result.dropped if d["kind"] == "claim_recited"),
                "questions_settled": sum(1 for d in result.dropped if d["kind"] == "question_settled"),
                "label_repairs": sum(1 for d in result.dropped if d["kind"] == "label_repaired"),
                "final_claims": len(claims),
                "unsupported_final_claims": sum(1 for ok in supported if not ok),
                "not_allowed_detected": bool(r.not_allowed) if s.expect_not_allowed else None,
                "open_question_detected": bool(r.open_questions) if s.expect_open_question else None,
                "stale_citations": stale,
                "cost_usd": r.usage.cost_usd,
                "cost_by_step_usd": {k: round(v, 6) for k, v in result.cost_by_step.items()},
                "judge_cost_usd": judge_cost,
                "input_tokens": r.usage.input_tokens,
                "output_tokens": r.usage.output_tokens,
                "latency_ms": r.usage.latency_ms,
                "answer": r.model_dump(),
                "dropped": result.dropped,
                "error": None,
            }
            if on_row:
                on_row(row)
            return row

    if concurrency <= 1:
        new_rows = [await _eval_one(s) for s in pending]
    else:
        tasks = [asyncio.create_task(_eval_one(s)) for s in pending]
        try:
            new_rows = list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    rows = existing + new_rows

    all_rows, rows = rows, [r for r in rows if r["error"] is None]  # rows = answered scenarios
    draft = sum(r["draft_claims"] for r in rows)
    final = sum(r["final_claims"] for r in rows)
    lat = [r["latency_ms"] / 1000 for r in rows]
    accuracy = statistics.mean(r["accuracy"] for r in all_rows)  # failures count as 0
    halluc = sum(r["unsupported_final_claims"] for r in rows) / final if final else 0.0
    tuned = [r for r in all_rows if "holdout" not in r["tags"]]
    held = [r for r in all_rows if "holdout" in r["tags"]]
    with_evidence = [e for r in rows for e in r["evidence_in_sources"] if e is not None]
    settled_rows = [r for r in rows if not r["expect_open_question"]]
    unsettled_rows = [r for r in rows if r["expect_open_question"]]
    steps = sorted({k for r in rows for k in r["cost_by_step_usd"]})
    summary = {
        "scenarios": len(all_rows),
        "failed": [r["id"] for r in all_rows if r["error"] is not None],
        # quality = accuracy x (1 - hallucination rate): one number for comparing runs / model choices
        "quality": round(accuracy * (1 - halluc), 3),
        "quality_unrounded": accuracy * (1 - halluc),
        "accuracy_pct": _pct([r["accuracy"] for r in all_rows]),
        "accuracy_tuning_set_pct": _pct([r["accuracy"] for r in tuned]),
        "accuracy_holdout_pct": _pct([r["accuracy"] for r in held]),
        "key_point_coverage_pct": _pct([r["key_point_coverage"] for r in all_rows]),
        "forbidden_statements_made": sum(len(r["forbidden_stated"]) for r in rows),
        # retrieval, on the passages the draft model really received in this run
        "key_point_evidence_recall_pct": round(100 * sum(with_evidence) / len(with_evidence), 1) if with_evidence else None,
        "key_points_missed_with_evidence_in_sources": sum(len(r["missed_with_evidence_in_sources"]) for r in rows),
        "key_points_missed_evidence_not_retrieved": sum(len(r["missed_evidence_not_retrieved"]) for r in rows),
        # open questions: settled points raised as open (target 0), and how many are asked
        "settled_points_raised_as_open": sum(len(r["settled_raised_as_open"]) for r in rows),
        "boilerplate_open_questions": sum(r["boilerplate_open_questions"] for r in rows),
        "open_questions_per_answer_settled_scenarios": round(statistics.mean(r["open_questions"] for r in settled_rows), 2)
        if settled_rows
        else None,
        "open_questions_per_answer_unsettled_scenarios": round(statistics.mean(r["open_questions"] for r in unsettled_rows), 2)
        if unsettled_rows
        else None,
        "hallucination_rate_pct": round(100 * halluc, 1) if final else None,
        "pre_verification_unsupported_pct": round(
            100
            * (
                sum(r["dropped_claims"] for r in rows)
                + sum(r["rejected_claims"] for r in rows)
                + sum(r["unsupported_final_claims"] for r in rows)
            )
            / draft,
            1,
        )
        if draft
        else None,
        "claims_rejected_by_support_check": sum(r["rejected_claims"] for r in rows),
        "claims_kept_with_a_new_citation": sum(r["recited_claims"] for r in rows),
        "open_questions_settled_by_the_documents": sum(r["questions_settled"] for r in rows),
        "label_repairs": sum(r["label_repairs"] for r in rows),
        "citation_recall_pct": _pct([r["citation_recall"] for r in rows if r["citation_recall"] is not None]),
        "not_allowed_detection_pct": _pct([r["not_allowed_detected"] for r in rows if r["not_allowed_detected"] is not None]),
        "open_question_detection_pct": _pct([r["open_question_detected"] for r in rows if r["open_question_detected"] is not None]),
        "stale_citation_scenarios": sum(1 for r in rows if r["stale_citations"]),
        "cost_per_answer_usd": round(statistics.mean(r["cost_usd"] for r in rows), 6) if rows else None,
        "cost_by_step_usd": {k: round(statistics.mean(r["cost_by_step_usd"].get(k, 0.0) for r in rows), 6) for k in steps},
        "avg_input_tokens": int(statistics.mean(r["input_tokens"] for r in rows)) if rows else None,
        "avg_output_tokens": int(statistics.mean(r["output_tokens"] for r in rows)) if rows else None,
        "latency_p50_s": round(_percentile(lat, 0.5), 1) if lat else None,
        "latency_p95_s": round(_percentile(lat, 0.95), 1) if lat else None,
    }
    return {"summary": summary, "rows": all_rows}


def _failed_row(s: Scenario, exc: Exception) -> dict:
    return {
        "id": s.id,
        "tags": list(s.tags),
        "key_point_coverage": 0.0,
        "accuracy": 0.0,
        "key_points_missed": [k["point"] for k in s.key_points],
        "forbidden_stated": [],
        "citation_recall": None,
        "latency_ms": 0,
        "error": f"{type(exc).__name__}: {exc}",
    }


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


# ---- parallel load and provider failure ------------------------------------------------------------
def max_in_window(times: list[float], window_s: float = 60.0) -> int:
    """Largest number of events inside any window of `window_s` seconds."""
    times, best, lo = sorted(times), 0, 0
    for hi, t in enumerate(times):
        while t - times[lo] >= window_s:
            lo += 1
        best = max(best, hi - lo + 1)
    return best


async def evaluate_load(planner: Planner, gateway, scenarios: list[Scenario], concurrency: int, max_cost_usd: float) -> dict:
    """Fire `concurrency` different requests at once through the real pipeline and gateway."""
    import asyncio
    import time

    picked = [scenarios[i % len(scenarios)] for i in range(concurrency)]

    async def one(s: Scenario) -> dict:
        t0 = time.perf_counter()
        try:
            r = await planner.run(s.scenario, max_cost_usd)
        except Exception as exc:  # noqa: BLE001 - the benchmark records every failure type
            return {"id": s.id, "ok": False, "error": type(exc).__name__, "latency_ms": int((time.perf_counter() - t0) * 1000)}
        u = r.response.usage
        return {"id": s.id, "ok": True, "latency_ms": u.latency_ms, "cost_usd": u.cost_usd, "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens, "models": [m.model for m in u.models]}

    first = len(gateway.records)
    t0 = time.perf_counter()
    rows = await asyncio.gather(*(one(s) for s in picked))
    wall_ms = int((time.perf_counter() - t0) * 1000)
    records = list(gateway.records)[first:]

    ok = [r for r in rows if r["ok"]]
    per_model: dict[str, dict] = {}
    for rec in records:
        m = per_model.setdefault(rec.model_id, {"attempts": 0, "ok": 0, "errors": {}, "starts": []})
        m["attempts"] += 1
        m["starts"].append(rec.started)
        if rec.outcome == "ok":
            m["ok"] += 1
        else:
            m["errors"][rec.outcome] = m["errors"].get(rec.outcome, 0) + 1
    limits = {mid: gateway.models[mid].requests_per_minute for mid in per_model}
    models_summary = {
        mid: {"attempts": m["attempts"], "ok": m["ok"], "errors": m["errors"],
              "max_requests_in_any_60s": max_in_window(m["starts"]), "rpm_limit": limits[mid]}
        for mid, m in per_model.items()
    }
    primary = {s: gateway.chains[s][0] for s in gateway.chains}
    served_by_fallback = sum(1 for rec in records if rec.outcome == "ok" and rec.model_id != primary[rec.step])
    lat = [r["latency_ms"] for r in ok]
    return {
        "summary": {
            "concurrent_requests": concurrency,
            "succeeded": len(ok),
            "failed": {e: sum(1 for r in rows if r.get("error") == e) for e in {r.get("error") for r in rows if not r["ok"]}},
            "wall_s": round(wall_ms / 1000, 1),
            "latency_p50_s": round(_percentile(lat, 0.5) / 1000, 1) if lat else None,
            "latency_p95_s": round(_percentile(lat, 0.95) / 1000, 1) if lat else None,
            "chains": gateway.chains["plan"],
            "calls_served_by_fallback": served_by_fallback,
            "calls_diverted_at_rate_limit": {m: n for m, n in gateway.diverted.items() if n},
            "models": models_summary,
            "rate_limits_respected": all(v["max_requests_in_any_60s"] <= v["rpm_limit"] for v in models_summary.values()),
            # The meter's totals must equal the sum over every recorded call, including the calls of
            # requests that later failed (they were really spent).
            "token_totals_match": gateway.meter.input_tokens == sum(r.input_tokens for r in records)
            and gateway.meter.output_tokens == sum(r.output_tokens for r in records),
            "meter_input_tokens": gateway.meter.input_tokens,
            "meter_output_tokens": gateway.meter.output_tokens,
            "cost_overruns": gateway.overruns,
        },
        "rows": rows,
    }
