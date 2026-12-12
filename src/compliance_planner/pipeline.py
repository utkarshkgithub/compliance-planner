"""decompose (LLM) -> retrieve (local, optional rerank) -> plan (LLM) -> verify (code quote check + LLM support check)."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
import pathlib
import hashlib
import json
import logging
import time

from pydantic import BaseModel, ValidationError

from compliance_planner.cache import ResponseCache, fingerprint
from compliance_planner.index import Chunk, Index
from compliance_planner.llm import LLMError, ModelConfig, extract_json_object
from compliance_planner.llm.budget import BudgetExceeded, RequestBudget
from compliance_planner.llm.gateway import Gateway
from compliance_planner.precedence import Manifest
from compliance_planner.rerank import Reranker
from compliance_planner.schemas import (
    Citation,
    Decomposition,
    DraftCitation,
    DraftPlan,
    ModelUse,
    NotAllowed,
    OpenQuestion,
    PlanResponse,
    PlanStep,
    Usage,
)
from compliance_planner.verify import locate_quote

log = logging.getLogger(__name__)

STEPS = ("decompose", "plan", "verify")

PER_QUERY_K = 20  # results taken from each search query before they are fused
RETRIEVE_RRF_K = 15  # reciprocal-rank constant for fusing across decomposed queries
SCENARIO_QUERY_WEIGHT = 1.5  # the scenario itself counts more than each generated query
MAX_SOURCES = 40  # upper bound on passages; the character budget below is what normally decides
SOURCE_CHAR_BUDGET = 24_000  # text given to the draft model (~6k tokens)


__all__ = ["BudgetExceeded", "Gateway", "ModelOutputError", "Planner", "PlanResult", "chains_for_steps"]


class ModelOutputError(Exception):
    """The model did not return valid JSON for the expected shape, even after one repair attempt."""


DECOMPOSE_SYSTEM = """You prepare search queries over Indian SEBI and NSE regulatory documents on \
algorithmic trading, API trading, algo providers, research analysts and stock brokers.{catalog_block}

Given a business scenario, write 4 to 6 short, focused search queries (each 4 to 8 words; no long \
keyword lists) that together find every rule deciding whether and how the scenario can be done. Cover \
as applicable:
- each actor's registration, empanelment, or exemption, and whether an algo ID works across brokers
- thresholds and both sides of a limit (below vs. above 10 OPS / TOPS), NNF tagging, TAT, net worth, penalties
- technical controls (API registration, static IP owner, broker server hosting, OAuth/2FA, mock testing, RA rules)
- prohibitions and superseding/amending circulars

Return only JSON: {"queries": ["...", "..."]}"""


def _decompose_prompt(index: object, manifest: Manifest) -> str:
    catalog = index.catalog(manifest) if hasattr(index, "catalog") else ""
    block = f"\n\nIn-force documents and sections in the index:\n{catalog}" if catalog else ""
    return DECOMPOSE_SYSTEM.replace("{catalog_block}", block)

PLAN_SYSTEM = """You are a compliance planner for Indian securities rules (SEBI and NSE). You are \
given a business scenario and numbered SOURCES. Each source shows its document, page, precedence \
note, and optional section heading.

Rules:
1. Use ONLY the sources. Never use outside knowledge. If the sources do not settle a point the \
scenario asks or hinges on, put it in open_questions instead of guessing.
2. Every plan step and every not_allowed item must cite at least one source, using its label \
(e.g. "S3") and a short quote (one sentence or less) copied word for word from the passage text \
under that [S#] header—never quote the [S#] document/precedence/section header line itself.
3. Precedence: a superseding or amending document prevails over the document it amends; a FAQ \
is lower authority than the circulars; regulations prevail over circulars. Never state that a \
superseded circular (such as NSE/MSD/67753 dated 2025-04-29, replaced by NSE/INVG/73992 dated \
2026-04-30) is currently in force, even if a FAQ quotes it. Inside SEBI master circulars, \
operative Guidelines clauses (e.g., clause 1.9 allowing one-year advance fees) prevail over \
un-updated Annexure/MITC template wording elsewhere in the circular (e.g., an older one-quarter \
limit)—follow ONLY the updated operative rule. In "why", explicitly name both the prevailing \
document/date and the earlier circular/provision it overrides.
4. plan: the concrete steps and conditions needed to do the scenario compliantly. Put first the \
requirements that decide this scenario: who must register or be empanelled and with whom (for \
third-party algo providers/fintechs, empanelment is with the EXCHANGE—not merely the broker—while \
a broker's in-house algo does not need vendor empanelment), eligibility criteria, BOTH sides of any \
numeric threshold or distinction (below vs. at or above an order-per-second limit; white-box \
without SEBI reg vs. black-box requiring SEBI RA reg and fresh registration on logic change), exact \
milestone dates, monetary penalties/caps and suspension/revocation consequences (check any [TABLES] \
passages too), exact NNF ID prefixes and Algo ID codes (including generic Algo ID and 13th-digit \
digits where stated), hosting location (algo-provider strategies are hosted on the broker's \
servers), agent/principal role, multi-broker Algo ID reuse, and explicit exemptions with their \
stated rationale (e.g. profit/loss vs RMS responsibility, or maintaining research reports on record). \
Apply each rule strictly to the actor and section it is written for:
- Retail direct-API rules ("Client Direct API" / "client generated algos": client provides own \
static IP and hosts own algo) apply ONLY to tech-savvy retail investors who write their own code—\
NEVER say end users of a third-party algo provider/fintech app must provide their own static IP \
(even where text mentions "vendor or the client", for vendor-provided algos the whitelisted static \
IP belongs to the vendor or broker).
- Section 12 / 12.1 ("Empanelment of Vendors for providing software used in trading and risk \
management" / "Charges for empanelment": Rs 10 lakh / Rs 2.50 lakh / Rs 5,000) applies ONLY to \
Software Vendors, NEVER to Section 15 Algo Providers (for whom no fee is stated).
5. not_allowed: anything in the scenario the rules forbid, together with exact penalties/caps and \
the concrete nearest allowed alternative from the sources.
6. open_questions: ONLY include genuine unresolved points asked by the scenario or deciding its \
compliance when the sources leave that point unstated. Never ask about unrequested forms, text of \
referenced Annexures (e.g. Annexure 9) or external referenced circular numbers (e.g. cyber security \
circulars), fee schedules, turnaround times, penalties, audit procedures, or hypothetical extensions \
the scenario did not ask for. When the scenario DOES explicitly ask about an unstated fee (e.g. \
Algo Provider fee), a missed-deadline consequence (do NOT claim provisional empanelment \
automatically lapses/terminates unless a source explicitly states that consequence—state the \
deadline and put the consequence in open_questions), an unlisted asset class/offshore venue, or \
whether a novel tool (like an AI chatbot) satisfies a rule's definition, do NOT guess or classify \
it as forbidden in either "step" or "why"—state only the document's exact rule in "plan"/"why" and \
always raise the unaddressed point in open_questions (never omit it from open_questions even if \
"why" notes silence). Never put or second-guess a rule or numeric threshold stated in SOURCES \
(e.g. 10 OPS TOPS threshold, broker-server hosting, ISO 27001, generic Algo IDs, in-house \
empanelment exemptions) in open_questions. In why_unclear, state what the sources say and what they \
leave out. Return [] if settled.

Return only JSON with this shape:
{"plan": [{"step": "...", "why": "...", "citations": [{"source": "S1", "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [{"source": "S2", "quote": "..."}]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}]}"""


SUPPORT_SYSTEM = """You check a compliance answer against its sources. For each numbered claim you \
get the claim and the exact text quoted from the cited document (with document, page, and optional \
section heading). Decide whether the quoted text supports the claim: it must state it or directly \
imply it for the same actor/section. Contrasting a compliant rule with an example from a user \
question (e.g. stating orders must route via India rather than an offshore location, or using a \
unique key rather than a shared key) IS supported when the rule itself comes from the quote. \
Reject (supported=false) when the quote is on a different topic, applies a rule to the wrong actor \
or section (e.g. Section A Client Direct API static IP applied to fintech end users, or Section 12 \
/ 12.1 Software Vendor fees applied to Algo Providers), asserts a superseded rule/circular, invents \
"no fee" from silence, invents an unstated lapse/prohibition (such as provisional empanelment \
automatically lapsing or AI code being explicitly disqualified or offshore crypto being prohibited \
when unmentioned), or adds unstated numbers, turnaround times, or dates.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""

RESOLVE_SYSTEM = """You check open questions from a compliance answer against passages of Indian \
SEBI and NSE regulatory documents (showing document, page, and section heading). Each numbered \
QUESTION claims the documents leave a point open, and names the passages found for it.

Mark settled=true ONLY if one of its passages explicitly and directly states the requested number, \
threshold, rule, prohibition, or yes/no answer for the SAME actor in the QUESTION (for example \
the 10 OPS TOPS threshold, generic algo ID '99999', broker-server hosting, no empanelment needed \
for in-house algos, multi-broker Algo ID reuse, or per-family/accredited caps). NEVER guess, infer \
"no fee" from silence, infer automatic lapse/termination, invert a rule, or apply a rule across \
actors or sections—specifically, Section 12 / 12.1 ("Charges for empanelment": Rs 10 lakh / \
Rs 2.50 lakh / Rs 5,000) applies ONLY to Software Vendors and NEVER settles Algo Provider fees \
under Section 15. Mark settled=false whenever the passages leave that specific edge case, novel \
tech tool (AI chatbot), unlisted product (copy trading), offshore asset/market, Algo Provider fee, \
or missed-deadline consequence unstated.

For a settled question give the passage label, a quote of one sentence or less copied word for word \
from that passage body, and a concise one-sentence answer stating ONLY what that cited quote \
directly supports (do not pull unquoted claims from the question into the answer sentence).
Return only JSON: {"results": [{"id": 1, "settled": true, "source": "P2", "quote": "...", "answer": "..."}, \
{"id": 2, "settled": false}]}"""

RESOLVE_PASSAGES = 6  # passages searched for each open question

NO_SUPPORTED_PLAN = OpenQuestion(
    question="Can a compliant plan for this scenario be established from the documents?",
    why_unclear=(
        "The passages found in the documents do not state a rule that settles this scenario, so no plan "
        "is given rather than an unsupported one."
    ),
)


class _Verdict(BaseModel):
    id: int
    supported: bool


class _Verdicts(BaseModel):
    results: list[_Verdict]


class _Resolution(BaseModel):
    id: int
    settled: bool
    source: str = ""
    quote: str = ""
    answer: str = ""


class _Resolutions(BaseModel):
    results: list[_Resolution]


@dataclass
class PlanResult:
    response: PlanResponse
    sources: list[Chunk]
    dropped: list[dict]  # claims removed by verification, for inspection
    cached: bool = False  # served from the response cache (no model calls, no cost)
    cost_by_step: dict[str, float] = field(default_factory=dict)  # USD per step, for benchmark reports


class Planner:
    def __init__(
        self,
        index: Index,
        manifest: Manifest,
        gateway: Gateway,
        cache: "ResponseCache[PlanResult] | None" = None,
        request_timeout_s: float | None = None,
        reranker: Reranker | None = None,
        max_sources: int = MAX_SOURCES,
    ) -> None:
        self._request_timeout_s = request_timeout_s
        self._reranker = reranker if reranker is not None and reranker.active else None
        self._max_sources = max_sources
        self.rerank_stats = {"reranked": 0, "fell_back": 0}
        missing = set(STEPS) - set(gateway.chains)
        if missing:
            raise ValueError(f"no model configured for steps: {sorted(missing)}")
        self._index = index
        self._manifest = manifest
        self._gateway = gateway
        self.chains = {s: list(gateway.chains[s]) for s in STEPS}  # model chain per step, for reports
        self._allowed_docs = {d for d in manifest.docs if manifest.in_force(d)}
        self._cache = cache
        self._decompose_system = _decompose_prompt(index, manifest)
        # Identifies who writes the search queries, so saved benchmark queries are not reused across models or prompts.
        self.decompose_fingerprint = fingerprint({"prompt": self._decompose_system, "model": self.chains["decompose"][0]})
        self.config_fingerprint = fingerprint(
            {
                "prompts": [self._decompose_system, PLAN_SYSTEM, SUPPORT_SYSTEM, RESOLVE_SYSTEM],
                "models": {
                    s: [[m.id, m.api, m.base_url, m.model, m.sampling(), m.extra_body] for m in gateway.chain(s)] for s in STEPS
                },
                "retrieval": [PER_QUERY_K, RETRIEVE_RRF_K, SCENARIO_QUERY_WEIGHT, max_sources, SOURCE_CHAR_BUDGET],
                "rerank": [reranker.cfg.model, reranker.cfg.base_url, reranker.cfg.pool_k] if self._reranker else None,
                "index": getattr(index, "fingerprint", None),
                "manifest": [manifest.as_of, hashlib.sha256(repr(sorted(manifest.docs.items())).encode()).hexdigest()],
            }
        )

    async def run(self, scenario: str, max_cost_usd: float) -> PlanResult:
        """Answer a scenario; identical scenarios under the same configuration are served from cache."""
        if self._cache is None:
            return await self._run(scenario, max_cost_usd)
        started = time.perf_counter()
        key = self._cache.key(scenario, self.config_fingerprint)
        result, hit = await self._cache.get_or_compute(key, lambda: self._run(scenario, max_cost_usd), rerun_on=(BudgetExceeded,))
        if not hit:
            return result
        # A cached answer costs nothing for this request: report this request's own usage.
        response = result.response.model_copy(deep=True)
        response.usage = Usage(latency_ms=int((time.perf_counter() - started) * 1000))
        return PlanResult(response=response, sources=result.sources, dropped=result.dropped, cached=True)

    async def _run(self, scenario: str, max_cost_usd: float) -> PlanResult:
        started = time.perf_counter()
        deadline = None if self._request_timeout_s is None else time.monotonic() + self._request_timeout_s
        ledger = RequestBudget(cap_usd=max_cost_usd, deadline=deadline)

        queries = await self.decompose(scenario, ledger)
        sources = await self.select_sources(scenario, queries, ledger)

        if not sources:
            response = PlanResponse(plan=[], not_allowed=[], open_questions=[NO_SUPPORTED_PLAN], usage=Usage())
            dropped: list[dict] = []
        else:
            user = (
                f"Today's date: {self._manifest.as_of}\n\nScenario:\n{scenario}\n\n"
                f"SOURCES:\n{self._format_sources(sources)}"
            )
            draft = await self._call_json("plan", PLAN_SYSTEM, user, DraftPlan, ledger, 8192)

            response, dropped = self._verify(draft, sources)
            rejected = await self._check_support(response, dropped, ledger, scenario=scenario, sources=sources)
            for item in rejected:
                dropped.append({"kind": "claim_rejected", "claim": item.step if isinstance(item, PlanStep) else f"Not allowed: {item.what}"})
            await self._resolve(response, dropped, ledger)
            self._name_relied_on(response)
            if not response.plan and not response.not_allowed:
                response.open_questions.append(NO_SUPPORTED_PLAN)
        response.usage = Usage(
            cost_usd=round(ledger.spent_usd, 6),
            input_tokens=ledger.input_tokens,
            output_tokens=ledger.output_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            models=[ModelUse(step=step, model=model_id) for step, model_id in ledger.calls],
        )
        return PlanResult(response=response, sources=sources, dropped=dropped, cost_by_step=dict(ledger.cost_by_step))

    async def decompose(self, scenario: str, ledger: RequestBudget | None = None) -> list[str]:
        """Scenario -> search queries (the scenario itself is always the first query)."""
        ledger = ledger or RequestBudget(cap_usd=float("inf"))
        decomposition = await self._call_json(
            "decompose", self._decompose_system, f"Scenario:\n{scenario}", Decomposition, ledger, 1024
        )
        return [scenario, *decomposition.queries[:6]]

    async def select_sources(self, scenario: str, queries: list[str], ledger: RequestBudget | None = None) -> list[Chunk]:
        """The passages the draft model sees: reranked when a reranker is configured, else `retrieve`."""
        if self._reranker is not None:
            chosen = await self._rerank(scenario, queries, ledger or RequestBudget(cap_usd=float("inf")))
            if chosen is not None:
                self.rerank_stats["reranked"] += 1
                return chosen
            self.rerank_stats["fell_back"] += 1
        return await asyncio.to_thread(self.retrieve, queries)  # CPU work off the event loop

    def _pool(self, queries: list[str], k: int) -> list[Chunk]:
        pool: dict[str, Chunk] = {}
        for q in queries:
            for c in self._index.search(q, self._allowed_docs, k=k):
                pool.setdefault(c.id, c)
        return list(pool.values())

    async def _rerank(self, scenario: str, queries: list[str], ledger: RequestBudget) -> list[Chunk] | None:
        reranker = self._reranker
        assert reranker is not None
        pool = await asyncio.to_thread(self._pool, queries, reranker.cfg.pool_k)
        if not pool:
            return None
        texts = [c.text for c in pool]
        try:
            reservation = await self._gateway.meter.reserve(
                ledger, reranker.cfg.cost_usd(reranker.estimate_tokens(scenario, texts))
            )
        except BudgetExceeded:
            return None
        ranking = await reranker.rerank(scenario, texts)
        if ranking is None:
            await self._gateway.meter.settle(ledger, reservation, 0.0)
            return None
        await self._gateway.meter.settle(ledger, reservation, reranker.cfg.cost_usd(ranking.tokens))
        ledger.calls.append(("rerank", reranker.cfg.model))
        ledger.cost_by_step["rerank"] = ledger.cost_by_step.get("rerank", 0.0) + reranker.cfg.cost_usd(ranking.tokens)
        chosen: list[Chunk] = []
        used = 0
        for i in ranking.order:
            c = pool[i]
            if len(chosen) >= self._max_sources:
                break
            if used + len(c.text) > SOURCE_CHAR_BUDGET:
                continue
            chosen.append(c)
            used += len(c.text)
        return sorted(chosen, key=lambda c: self._manifest.uncertain(c.doc))

    def retrieve(self, queries: list[str]) -> list[Chunk]:
        """Passages for the draft model: one ranking fused across all queries, filled to a text budget.

        Each query's top results add 1 / (60 + rank) to a passage's score (reciprocal-rank fusion),
        so a passage several queries agree on ranks high even if no single query puts it first.
        The first query is the scenario itself and counts more. Documents of uncertain status come
        after everything else. Measured against per-query round-robin with fixed slots for amending
        documents: the passages holding the answer's key facts reached the model more often at the
        same amount of text.
        """
        score: dict[str, float] = {}
        found: dict[str, Chunk] = {}
        for qi, q in enumerate(queries):
            weight = SCENARIO_QUERY_WEIGHT if qi == 0 else 1.0
            for rank, c in enumerate(self._index.search(q, self._allowed_docs, k=PER_QUERY_K)):
                score[c.id] = score.get(c.id, 0.0) + weight / (RETRIEVE_RRF_K + rank + 1)
                found[c.id] = c
        ranked = sorted(found.values(), key=lambda c: (self._manifest.uncertain(c.doc), -score[c.id]))
        chosen: list[Chunk] = []
        used = 0
        for c in ranked:
            if len(chosen) >= self._max_sources:
                break
            if used + len(c.text) > SOURCE_CHAR_BUDGET:
                continue
            chosen.append(c)
            used += len(c.text)
        return chosen

    def _passage_header(self, label: str, c: Chunk) -> str:
        pages = f"pages {c.page}-{c.pages[-1]}" if c.page_starts else f"page {c.page}"
        heading = f" | section: {c.heading}" if c.heading else ""
        return f"[{label}] {c.doc}, {pages} | {self._manifest.annotation(c.doc)}{heading}"

    def _format_sources(self, sources: list[Chunk]) -> str:
        return "\n\n".join(f"{self._passage_header(f'S{i}', c)}\n{c.text.strip()}" for i, c in enumerate(sources, start=1))

    def _verify(self, draft: DraftPlan, sources: list[Chunk]) -> tuple[PlanResponse, list[dict]]:
        by_label = {f"S{i}": c for i, c in enumerate(sources, start=1)}
        dropped: list[dict] = []

        def locate(cit: DraftCitation) -> tuple[Chunk, tuple[str, int]] | None:
            cited = by_label.get(cit.source.strip().strip("[]").upper())
            if cited and (hit := locate_quote(cit.quote, cited.text)):
                return cited, hit
            # The quote may be real but attributed to the wrong label: repair it deterministically
            # to a retrieved source (non-uncertain sources prevail, preserving retrieval rank).
            found = [(c, h) for c in sources if c is not cited and (h := locate_quote(cit.quote, c.text))]
            if found:
                chosen = min(found, key=lambda pair: self._manifest.uncertain(pair[0].doc))
                dropped.append({"kind": "label_repaired", "source": cit.source, "to": chosen[0].id})
                return chosen
            return None

        def resolve(cits: list[DraftCitation]) -> list[Citation]:
            out = []
            for cit in cits:
                hit = locate(cit)
                if hit:
                    chunk, (span, at) = hit
                    # The page is where the quoted text is printed (a passage may run over a page break).
                    out.append(Citation(document=chunk.doc, page=chunk.page_at(at), quote=span))
                else:
                    dropped.append({"kind": "citation", "source": cit.source, "quote": cit.quote})
            return out

        plan = []
        for s in draft.plan:
            cits = resolve(s.citations)
            if cits:
                plan.append(PlanStep(step=s.step, why=s.why, citations=cits))
            else:
                dropped.append({"kind": "plan_step", "step": s.step})
        not_allowed = []
        for n in draft.not_allowed:
            cits = resolve(n.citations)
            if cits:
                not_allowed.append(NotAllowed(what=n.what, alternative=n.alternative, citations=cits))
            else:
                dropped.append({"kind": "not_allowed", "what": n.what})
        response = PlanResponse(plan=plan, not_allowed=not_allowed, open_questions=draft.open_questions, usage=Usage())
        return response, dropped

    def _name_relied_on(self, response: PlanResponse) -> None:
        named: set[str] = set()

        def notes(cits: list[Citation]) -> str:
            out = []
            for c in cits:
                if c.document not in named and (note := self._manifest.relied_on(c.document)):
                    named.add(c.document)
                    out.append(note)
            return " ".join(out)

        for step in response.plan:
            if note := notes(step.citations):
                step.why = f"{step.why} {note}"
        for item in response.not_allowed:
            if note := notes(item.citations):
                item.alternative = f"{item.alternative} {note}"

    def _chunk_for_citation(self, c: Citation, sources: Sequence[Chunk]) -> Chunk | None:
        pool: list[Chunk] = list(sources)
        index_chunks = getattr(self._index, "chunks", ())
        if index_chunks:
            pool.extend(index_chunks)
        for ch in pool:
            if ch.doc == c.document and locate_quote(c.quote, ch.text):
                return ch
        return None

    async def _judge_support(
        self,
        plan: list[PlanStep],
        not_allowed: list[NotAllowed],
        dropped: list[dict],
        ledger: RequestBudget,
        *,
        scenario: str = "",
        sources: Sequence[Chunk] = (),
        keep_on_error: bool = True,
    ) -> tuple[list[PlanStep], list[NotAllowed], list[PlanStep | NotAllowed]]:
        """Run `SUPPORT_SYSTEM` over `(plan, not_allowed)` and split into `(kept_plan, kept_na, rejected)`."""
        claims = [(p.step, p.citations) for p in plan] + [
            (f"Not allowed: {n.what}", n.citations) for n in not_allowed
        ]
        if not claims:
            return list(plan), list(not_allowed), []

        claim_lines: list[str] = []
        for i, (claim, cits) in enumerate(claims, start=1):
            c_refs: list[str] = []
            for c in cits:
                ch = self._chunk_for_citation(c, sources)
                sec = f", section: {ch.heading}" if ch is not None and ch.heading else ""
                c_refs.append(f'"{c.quote}" ({c.document}, p.{c.page}{sec})')
            claim_lines.append(f"{i}. CLAIM: {claim}\n   QUOTED: " + " | ".join(c_refs))
        text = "\n\n".join(claim_lines)

        try:
            verdicts = await self._call_json("verify", SUPPORT_SYSTEM, text, _Verdicts, ledger, 2048)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "support_check_failed", "reason": type(exc).__name__})
            if keep_on_error:
                return list(plan), list(not_allowed), []
            return [], [], [*plan, *not_allowed]
        unsupported = {v.id for v in verdicts.results if not v.supported}

        rejected: list[PlanStep | NotAllowed] = []
        kept_plan: list[PlanStep] = []
        for i, p in enumerate(plan, start=1):
            (rejected if i in unsupported else kept_plan).append(p)
        kept_na: list[NotAllowed] = []
        for j, n in enumerate(not_allowed, start=len(plan) + 1):
            (rejected if j in unsupported else kept_na).append(n)
        return kept_plan, kept_na, rejected

    async def _check_support(
        self,
        response: PlanResponse,
        dropped: list[dict],
        ledger: RequestBudget,
        *,
        scenario: str = "",
        sources: Sequence[Chunk] = (),
    ) -> list[PlanStep | NotAllowed]:
        """Ask the verify model whether each surviving quote supports its claim.

        Claims it rejects are removed rather than kept or turned into open questions; `_verify`
        already repaired labels so surviving claims have real verbatim quotes. If the verifier fails,
        claims are kept.
        """
        kept_plan, kept_na, rejected = await self._judge_support(
            response.plan,
            response.not_allowed,
            dropped,
            ledger,
            scenario=scenario,
            sources=sources,
            keep_on_error=True,
        )
        response.plan, response.not_allowed = kept_plan, kept_na
        return rejected

    async def _resolve(
        self,
        response: PlanResponse,
        dropped: list[dict],
        ledger: RequestBudget,
    ) -> None:
        """Check drafted open questions against the documents themselves.

        Code searches the index for each question and the verify model checks whether a passage
        directly answers it, with a verbatim quote verified in code. Settled questions become cited
        plan steps; genuinely open questions stay open.
        """
        response.open_questions = [q for q in response.open_questions if q.question.strip() and q.why_unclear.strip()]
        items = list(response.open_questions)
        if not items:
            return

        def search_all() -> list[list[Chunk]]:
            return [self._index.search(item.question, self._allowed_docs, k=RESOLVE_PASSAGES) for item in items]

        labelled: dict[str, tuple[str, Chunk]] = {}  # chunk id -> (label, chunk)
        blocks = []
        for n, (item, chunks) in enumerate(zip(items, await asyncio.to_thread(search_all)), start=1):
            labels = [labelled.setdefault(c.id, (f"P{len(labelled) + 1}", c))[0] for c in chunks]
            blocks.append(f"{n}. QUESTION: {item.question}\n   PASSAGES: {', '.join(labels) or 'none'}")
        passages = "\n\n".join(
            f"{self._passage_header(label, c)}\n{c.text.strip()}"
            for label, c in labelled.values()
        )
        user = "ITEMS:\n" + "\n\n".join(blocks) + f"\n\nPASSAGES:\n{passages}"
        try:
            verdicts = {v.id: v for v in (await self._call_json("verify", RESOLVE_SYSTEM, user, _Resolutions, ledger, 2048)).results}
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "resolve_failed", "reason": type(exc).__name__})
            verdicts = {}
        by_label = {label: c for label, c in labelled.values()}

        def citation(v: _Resolution | None) -> Citation | None:
            if v is None or not v.settled:
                return None
            c = by_label.get(v.source.strip().strip("[]").upper())
            if c is not None and (hit := locate_quote(v.quote, c.text)):
                return Citation(document=c.doc, page=c.page_at(hit[1]), quote=hit[0])
            return None

        still_open: list[OpenQuestion] = []
        settled_pairs: list[tuple[PlanStep, OpenQuestion]] = []
        for n, item in enumerate(items, start=1):
            verdict = verdicts.get(n)
            cit = citation(verdict)
            if cit is not None and verdict is not None and verdict.answer.strip():
                step = PlanStep(
                    step=verdict.answer.strip(),
                    why=f"Settles a point first raised as open: {item.question}",
                    citations=[cit],
                )
                settled_pairs.append((step, item))
            else:
                still_open.append(item)

        if settled_pairs:
            # Verify settled answers truly follow from the cited quote & section (never guess from silence).
            settled_steps = [step for step, _ in settled_pairs]
            kept_steps, _, _ = await self._judge_support(
                settled_steps, [], dropped, ledger, sources=[c for _, c in labelled.values()], keep_on_error=False
            )
            kept_ids = {id(s) for s in kept_steps}
            for step, item in settled_pairs:
                if id(step) in kept_ids:
                    response.plan.append(step)
                    dropped.append({"kind": "question_settled", "question": item.question})
                else:
                    still_open.append(item)
                    dropped.append({"kind": "question_settle_rejected", "question": item.question})
        response.open_questions = still_open

    async def _call_json(
        self,
        step: str,
        system: str,
        user: str,
        shape: type[BaseModel],
        ledger: RequestBudget,
        max_tokens: int,
    ):
        # A model that answers but cannot produce the required JSON (even after one repair
        # attempt) is treated like a failing provider: the next model in the step's chain is tried.
        failed: list[str] = []
        while True:
            prompt = user
            for attempt in range(2):
                # The gateway enforces limits, retries, fallback and the cost caps (before the call).
                resp = await self._gateway.complete(step, system, prompt, max_tokens, ledger, skip=set(failed))
                try:
                    return shape.model_validate(extract_json_object(resp.text))
                except (ValueError, ValidationError) as exc:
                    log.warning("%s: invalid JSON from %s (attempt %d): %s", step, resp.model_id, attempt + 1, exc)
                    prompt = (
                        f"{user}\n\nYour previous answer was not valid JSON for the required shape "
                        f"({str(exc)[:300]}). Return only the JSON object."
                    )
            failed.append(resp.model_id)
            if not any(m.id not in failed and self._gateway.usable(m) for m in self._gateway.chain(step)):
                raise ModelOutputError(f"{step}: no model returned valid JSON (tried {failed})")


STEP_ALIASES = {"understand": "decompose", "draft": "plan"}  # names used by the assignment guide


class UnknownSelectedModels(ValueError):
    """selected.yaml names models the current models.yaml does not define (e.g. a new model set)."""


def chains_for_steps(
    models: list[ModelConfig], model_id: str | None = None, selected: dict | None = None
) -> dict[str, list[str]]:
    """Model chain per step: the chosen model first, then its fallbacks.

    With a `config/selected.yaml` (written by `optimize`): its `steps` and `fallbacks`. Without
    one: MODEL_ID (or the first configured model) for every step, and every other configured
    model as a fallback, in config order.
    """
    if not models:
        raise ValueError("no models configured")
    ids = [m.id for m in models]
    if model_id and model_id not in ids:
        raise ValueError(f"MODEL_ID={model_id!r} is not in models.yaml ({sorted(ids)})")
    if selected:
        steps = {STEP_ALIASES.get(k, k): v for k, v in (selected.get("steps") or {}).items()}
        fallbacks = {STEP_ALIASES.get(k, k): v or [] for k, v in (selected.get("fallbacks") or {}).items()}
        missing = set(STEPS) - set(steps)
        if missing:
            raise ValueError(f"selected config has no model for steps: {sorted(missing)}")
        chains = {s: [steps[s], *[m for m in fallbacks.get(s, []) if m != steps[s]]] for s in STEPS}
        unknown = {m for c in chains.values() for m in c} - set(ids)
        if unknown:
            raise UnknownSelectedModels(f"selected config references models not in models.yaml: {sorted(unknown)}")
        return chains
    primary = model_id or ids[0]
    return {s: [primary, *[m for m in ids if m != primary]] for s in STEPS}


def load_selected(path: pathlib.Path) -> dict | None:
    if not path.is_file():
        return None
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in selected config {path}: {exc}") from exc
    if data is not None and not isinstance(data, dict):
        raise ValueError(f"selected config {path} must be a mapping, got {type(data).__name__}")
    return data or None


def dump_result(result: PlanResult) -> str:
    return json.dumps(result.response.model_dump(), indent=2, ensure_ascii=False)
