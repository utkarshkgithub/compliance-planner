"""decompose (LLM) -> retrieve (local, optional rerank) -> plan (LLM) -> verify (code quote check + LLM support check)."""

import asyncio
import re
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
from compliance_planner.llm import LLMError, LLMTimeout, ModelConfig, extract_json_object
from compliance_planner.llm.budget import RAISE_CAP_HINT, BudgetExceeded, RequestBudget, RequestCapExceeded
from compliance_planner.llm.gateway import CHARS_PER_TOKEN_WORST_CASE, Gateway, estimate_tokens
from compliance_planner.precedence import Manifest
from compliance_planner.rerank import Reranker
from compliance_planner.schemas import (
    MAX_SCENARIO_CHARS,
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
# Share of the request deadline the understand step may use (a fifth: 60 s of the default 300 s).
UNDERSTAND_TIME_SHARE = 0.2

PER_QUERY_K = 80  # results taken from each search query before they are fused (80 beat 20 on key-point recall)
RETRIEVE_RRF_K = 15  # reciprocal-rank constant for fusing across decomposed queries
SCENARIO_QUERY_WEIGHT = 1.5  # the scenario itself counts more than each generated query
MAX_SOURCES = 40  # upper bound on passages; the character budget below is what normally decides
SOURCE_CHAR_BUDGET = 24_000  # text given to the draft model (~6k tokens)
# Each passage's header: "[S12] <file>, pages 11-12 | <precedence note> | section: <title>". The file name and
# note come from the manifest; this covers the rest, section titles included (the longest is ~100 characters).
PASSAGE_HEADER_EXTRA_CHARS = 160

# Output allowance per call. The cost cap is sized from these, so the call sites use them too.
DECOMPOSE_MAX_TOKENS = 1024
DRAFT_MAX_TOKENS = 8192
VERIFY_MAX_TOKENS = 2048
CALL_ATTEMPTS = 2  # a call may be made twice: one repair of invalid JSON, or one shorter retry of a cut-off draft


__all__ = ["BudgetExceeded", "Gateway", "ModelOutputError", "Planner", "PlanResult", "chains_for_steps"]


class ModelOutputError(Exception):
    """The model did not return valid JSON for the expected shape, even after one repair attempt."""


DECOMPOSE_SYSTEM = """You prepare search queries over Indian SEBI and NSE regulatory documents on \
algorithmic trading, API trading, algo providers, research analysts and stock brokers.{catalog_block}

Given a business scenario, write 4 to 6 short, focused search queries (each 4 to 8 words; no long \
keyword lists) that together find every rule deciding whether and how the scenario can be done. Cover \
as applicable:
- each actor's registration, empanelment or exemption, and with whom
- thresholds and limits that apply, on both sides
- technical, hosting and identification controls
- prohibitions, penalties, and documents that amend or supersede others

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
under that [S#] header. Never quote the header line itself.
3. Precedence: a superseding or amending document prevails over the document it amends; a FAQ \
is lower authority than the circulars; regulations prevail over circulars. Never state that a \
superseded document is in force, even if another source quotes it. Inside one document, an \
operative clause that was updated prevails over template or annexure wording that was not. In \
"why", name the prevailing document and the earlier one it overrides.
4. plan: the concrete steps and conditions needed to do the scenario compliantly. Put first the \
requirements that decide it: who must register or be empanelled, and with whom; eligibility \
criteria; both sides of any threshold or distinction the sources draw, with its number; dates, \
penalties and caps (check [TABLES] passages too); identifiers and codes exactly as the sources \
give them; where systems must be hosted; which party is principal and which is agent; and \
exemptions with their stated reason.
Apply each rule only to the actor and the section it is written for. A rule written for one kind \
of entity (for example a client writing its own algo) does not carry over to another (for example \
the users of a provider's product), even when the wording looks general.
5. not_allowed: anything in the scenario the rules forbid, with the penalties or caps the sources \
state and the nearest allowed alternative the sources support.
6. open_questions: only points the scenario asks about or depends on that the sources leave \
unstated. Never infer "no fee", "not allowed", "allowed" or "lapses" from silence: if the scenario \
asks about it and no source states it, state the rule the sources do give and raise the point \
here. Do not ask about details the scenario did not ask for (forms, referenced annexures, other \
circulars). Never list as open a point a source states, and never question a rule or number in \
the plan. In why_unclear, say what the sources state and what they leave out. Return [] if \
everything is settled.

Return only JSON with this shape:
{"plan": [{"step": "...", "why": "...", "citations": [{"source": "S1", "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [{"source": "S2", "quote": "..."}]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}]}"""


SUPPORT_SYSTEM = """You check a compliance answer against its sources. For each numbered claim you \
get the claim and the exact text quoted from the cited document (with document, page, and optional \
section heading). Decide whether the quoted text supports the claim: it must state it or directly \
imply it for the same actor and section. A claim that contrasts the rule with what the scenario \
proposes is supported when the rule itself comes from the quote.
Reject (supported=false) when the quote is on a different topic, applies a rule to a different \
actor or section than it is written for, relies on a superseded document, infers a fee, \
prohibition, permission or consequence from silence, or adds numbers, dates or time limits the \
quote does not state.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""

RESOLVE_SYSTEM = """You check open questions from a compliance answer against passages of Indian \
SEBI and NSE regulatory documents (showing document, page, and section heading). Each numbered \
QUESTION claims the documents leave a point open, and names the passages found for it.

Mark settled=true ONLY if one of its passages directly states the answer (the number, threshold, \
rule, prohibition or yes/no) for the same actor and the same condition the question asks about. \
Mark settled=false when the passages only cover a different actor or section, a more general \
case than the one asked, or say nothing about it. Never infer an answer from silence.

For a settled question give the subject (the specific thing the question asks about, copied from \
the question: a named tool, product, market, event, threshold or condition), the passage label, a \
quote of one sentence or less copied word for word from that passage body, and a one-sentence answer \
stating only what that quote supports.
Return only JSON: {"results": [{"id": 1, "settled": true, "subject": "...", "source": "P2", "quote": "...", \
"answer": "..."}, {"id": 2, "settled": false}]}"""

PARTY_CHECK_SYSTEM = """You check who does what in a compliance answer about Indian SEBI and NSE rules. \
For each numbered claim you get the claim and the quotes it cites, each with its document's \
precedence note.

Check only the parties in these roles: who must act; with whom it registers or is empanelled; who \
approves or permits; who provides or owns a resource; who hosts; who is principal and who is agent.
Report a mismatch only when:
- the claim gives one of these roles to a different party than the quotes do, or merges two quotes \
about different parties into one duty;
- the claim says with whom a party registers or is empanelled, or who approves or permits it, and \
no quote names that party in that role; or
- the claim applies a rule to people in the scenario whom the quote's rule does not cover, \
including when a precedence note says a later document narrowed that rule to other people.
Do not report anything else: not added or missing details, timing, formats, documents, wording, or \
which document has more authority.

For each mismatch, give a corrected claim stating only what the quotes and notes support for the \
parties in the scenario, in the same form as the claim (for a "Not allowed: ... Alternative: ..." \
claim, keep both parts).
Return only JSON: {"results": [{"id": 1, "mismatch": false}, {"id": 2, "mismatch": true, \
"problem": "...", "corrected": "..."}]}"""

OPEN_FILTER_SYSTEM = """You review the open questions at the end of a compliance answer about Indian \
SEBI and NSE rules. An open question must be a point where the rules themselves are silent or \
contradict each other on something the scenario needs. You get the scenario, the answer's plan and \
not-allowed items, and the numbered open questions with the reason each was raised.

Give each question one type:
- gap: the rules are silent or contradict each other on a requirement the scenario needs, and the \
answer cannot be completed without it.
- answered: the plan, the not-allowed items or the stated reason already give the answer.
- reference: it asks for the contents of a form, annexure, format, checklist or other document the \
rules point to; the requirement (use or follow that document) is already the answer.
- delegated: the rules say who sets the value or decides the detail (for example a broker's own \
limits, or a figure an exchange publishes or a regulator prescribes from time to time).
- scenario_fact: it turns on a fact about the people or business in the scenario, not on what the \
rules say; the answer should state the rule for each case instead.
- commercial: business terms between the parties that no rule fixes.
A question asking for more detail than the rules give about a requirement they do state (its exact \
process, timeline, evidence, definition, format or list of criteria) is reference or delegated, not gap.
Choose gap only when none of the other types fits.

Return only JSON: {"results": [{"id": 1, "type": "gap"}, ...]}"""

_SUBJECT_STOPWORDS = frozenset(
    "the a an of for to in on by with and or is are be does do can what which who whether any this that "
    "its their under as at from it".split()
)


def _passage_names_subject(subject: str, question: str, passage: str) -> bool:
    """Whether the subject comes from the question and the passage names it.

    The subject's content words must appear in the question, and at least half of them (as whole
    words, plural allowed) in the passage: "TOPS limit" is named by a passage on TOPS, while "AI
    chatbot" is not named by a general definition of who develops their own algos.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", subject.lower()) if w not in _SUBJECT_STOPWORDS and len(w) > 1]
    if not words:
        return False
    q, p = question.lower(), passage.lower()
    if not all(re.search(rf"\b{re.escape(w)}", q) for w in words):
        return False
    named = sum(1 for w in words if re.search(rf"\b{re.escape(w)}s?\b", p))
    return named >= max(1, (len(words) + 1) // 2)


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
    subject: str = ""
    source: str = ""
    quote: str = ""
    answer: str = ""


class _Resolutions(BaseModel):
    results: list[_Resolution]


class _PartyVerdict(BaseModel):
    id: int
    mismatch: bool = False
    problem: str = ""
    corrected: str = ""


class _PartyVerdicts(BaseModel):
    results: list[_PartyVerdict]


class _QuestionType(BaseModel):
    id: int
    type: str


class _QuestionTypes(BaseModel):
    results: list[_QuestionType]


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
        answer_checks: bool = False,
    ) -> None:
        # The party check and the open-question filter (two more verify calls). The service and the
        # benchmark turn them on; unit tests that script every model reply leave them off.
        self._answer_checks = answer_checks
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

        def tokens(chars: int) -> int:
            return int(chars / CHARS_PER_TOKEN_WORST_CASE) + 16

        # Largest prompt each call can get, in the gateway's worst-case token estimate.
        self._decompose_input_tokens = tokens(len(self._decompose_system) + MAX_SCENARIO_CHARS + 100)
        header = PASSAGE_HEADER_EXTRA_CHARS + max((len(d) + len(manifest.annotation(d)) for d in self._allowed_docs), default=0)
        self._draft_input_tokens = tokens(len(PLAN_SYSTEM) + MAX_SCENARIO_CHARS + SOURCE_CHAR_BUDGET + header * max_sources + 100)
        self._support_input_tokens = tokens(len(SUPPORT_SYSTEM)) + DRAFT_MAX_TOKENS  # the claims come from the draft
        self._resolve_input_tokens = tokens(len(RESOLVE_SYSTEM) + SOURCE_CHAR_BUDGET)  # ~6 passages per open question
        # The party check sees every claim with its quotes and precedence notes; the filter the whole answer.
        self._party_input_tokens = tokens(len(PARTY_CHECK_SYSTEM) + MAX_SCENARIO_CHARS + header * max_sources) + DRAFT_MAX_TOKENS
        self._filter_input_tokens = tokens(len(OPEN_FILTER_SYSTEM) + MAX_SCENARIO_CHARS) + DRAFT_MAX_TOKENS
        self._page_chunks: dict[tuple[str, int], list[Chunk]] | None = None
        # Identifies who writes the search queries, so saved benchmark queries are not reused across models or prompts.
        self.decompose_fingerprint = fingerprint({"prompt": self._decompose_system, "model": self.chains["decompose"][0]})
        self.config_fingerprint = fingerprint(
            {
                "prompts": [self._decompose_system, PLAN_SYSTEM, SUPPORT_SYSTEM, RESOLVE_SYSTEM, PARTY_CHECK_SYSTEM, OPEN_FILTER_SYSTEM],
                "models": {
                    s: [[m.id, m.api, m.base_url, m.model, m.sampling(), m.extra_body] for m in gateway.chain(s)] for s in STEPS
                },
                "retrieval": [PER_QUERY_K, RETRIEVE_RRF_K, SCENARIO_QUERY_WEIGHT, max_sources, SOURCE_CHAR_BUDGET],
                "rerank": [reranker.cfg.model, reranker.cfg.base_url, reranker.cfg.pool_k] if self._reranker else None,
                "index": getattr(index, "fingerprint", None),
                "manifest": [manifest.as_of, hashlib.sha256(repr(sorted(manifest.docs.items())).encode()).hexdigest()],
            }
        )

    def _draft_and_checks_usd(self, draft_input_tokens: int, whole_chain: bool) -> float:
        g = self._gateway
        return (
            g.worst_call_usd("plan", draft_input_tokens, DRAFT_MAX_TOKENS, whole_chain)
            + g.worst_call_usd("verify", self._support_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
            + g.worst_call_usd("verify", self._resolve_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
            + (
                g.worst_call_usd("verify", self._party_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
                + g.worst_call_usd("verify", self._support_input_tokens, VERIFY_MAX_TOKENS, whole_chain)  # corrections re-checked
                + g.worst_call_usd("verify", self._filter_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
                if self._answer_checks else 0.0
            )
        )

    def answer_cost_bound(self) -> float:
        """Most one answer can cost with the configured models: the dearest model in each step's chain, the
        largest prompt each step can build, and every call made twice. The per-request cost cap when
        DEFAULT_MAX_COST_USD is unset, so a costlier model raises the cap with it."""
        decompose = self._gateway.worst_call_usd("decompose", self._decompose_input_tokens, DECOMPOSE_MAX_TOKENS, True)
        return CALL_ATTEMPTS * (decompose + self._draft_and_checks_usd(self._draft_input_tokens, True))

    def checked_answer_usd(self) -> float:
        """Most one answer costs on each step's first model with no retry: a cap below this refuses requests."""
        decompose = self._gateway.worst_call_usd("decompose", self._decompose_input_tokens, DECOMPOSE_MAX_TOKENS)
        return decompose + self._draft_and_checks_usd(self._draft_input_tokens, False)

    def _ensure_checks_affordable(self, ledger: RequestBudget, draft_input_tokens: int) -> None:
        """Fail before spending: a cap that cannot also pay for the two checks is refused now, rather than
        paying for a draft and then returning it with its checks skipped."""
        need = self._draft_and_checks_usd(draft_input_tokens, False)
        left = ledger.cap_usd - ledger.spent_usd - ledger.reserved_usd
        if need > left:
            raise RequestCapExceeded(
                f"this request's cost cap (${ledger.cap_usd:.4f}) is too low for a checked answer with the configured "
                f"models: the draft and its checks may cost up to ${need:.4f} and ${ledger.spent_usd:.4f} is "
                f"already spent. {RAISE_CAP_HINT}"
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

        queries = await self._understand(scenario, ledger)
        sources = await self.select_sources(scenario, queries, ledger)

        if not sources:
            response = PlanResponse(plan=[], not_allowed=[], open_questions=[NO_SUPPORTED_PLAN], usage=Usage())
            dropped: list[dict] = []
        else:
            user = (
                f"Today's date: {self._manifest.as_of}\n\nScenario:\n{scenario}\n\n"
                f"SOURCES:\n{self._format_sources(sources)}"
            )
            self._ensure_checks_affordable(ledger, estimate_tokens(PLAN_SYSTEM) + estimate_tokens(user))
            draft = await self._call_json("plan", PLAN_SYSTEM, user, DraftPlan, ledger, DRAFT_MAX_TOKENS)

            response, dropped = self._verify(draft, sources)
            rejected = await self._check_support(response, dropped, ledger, scenario=scenario, sources=sources)
            for item in rejected:
                dropped.append({"kind": "claim_rejected", "claim": item.step if isinstance(item, PlanStep) else f"Not allowed: {item.what}"})
            await self._resolve(response, dropped, ledger)
            fix_registration_parties(response, self._chunks_of_page, dropped)
            if self._answer_checks:
                await self._check_parties(response, dropped, ledger, scenario=scenario, sources=sources)
                await self._filter_open_questions(response, dropped, ledger, scenario)
            self._name_relied_on(response)
            name_source_labels(response, sources, self._manifest)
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

    async def _understand(self, scenario: str, ledger: RequestBudget) -> list[str]:
        """The understand step normally takes seconds. It may use at most UNDERSTAND_TIME_SHARE of the
        request's time, so a model hanging there cannot starve the draft step of the time it needs; if it
        runs out of time on every model, the scenario itself is the only search query."""
        full_deadline = ledger.deadline
        if full_deadline is not None and self._request_timeout_s:
            ledger.deadline = min(full_deadline, time.monotonic() + UNDERSTAND_TIME_SHARE * self._request_timeout_s)
        try:
            return await self.decompose(scenario, ledger)
        except LLMTimeout as exc:
            log.warning("decompose: no model answered in time (%s); searching with the scenario alone", exc)
            return [scenario]
        finally:
            ledger.deadline = full_deadline

    async def decompose(self, scenario: str, ledger: RequestBudget | None = None) -> list[str]:
        """Scenario -> search queries (the scenario itself is always the first query)."""
        ledger = ledger or RequestBudget(cap_usd=float("inf"))
        decomposition = await self._call_json(
            "decompose", self._decompose_system, f"Scenario:\n{scenario}", Decomposition, ledger, DECOMPOSE_MAX_TOKENS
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

        Each query's top results add 1 / (RETRIEVE_RRF_K + rank) to a passage's score (reciprocal-rank
        fusion), so a passage several queries agree on ranks high even if no single query puts it
        first. The first query is the scenario itself and counts more. Documents of uncertain status
        come after everything else. Measured against per-query round-robin with fixed slots for
        amending documents: the passages holding the answer's key facts reached the model more often
        at the same amount of text. Adding the nearest passage of each amending document, or the
        passages next to a top hit in the same section, did not raise that share further.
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
            verdicts = await self._call_json("verify", SUPPORT_SYSTEM, text, _Verdicts, ledger, VERIFY_MAX_TOKENS)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "support_check_failed", "reason": type(exc).__name__})
            log.warning("support check skipped (%s: %s); claims %s unchecked", type(exc).__name__, exc,
                        "returned" if keep_on_error else "removed")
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

    def _chunks_of_page(self, document: str, page: int) -> list[Chunk]:
        if self._page_chunks is None:
            self._page_chunks = {}
            for ch in getattr(self._index, "chunks", ()):
                pages = {ch.page, *(p for _, p in getattr(ch, "page_starts", ()) or ())}
                for pg in pages:
                    self._page_chunks.setdefault((ch.doc, pg), []).append(ch)
        return self._page_chunks.get((document, page), [])

    async def _check_parties(
        self, response: PlanResponse, dropped: list[dict], ledger: RequestBudget, *, scenario: str, sources: Sequence[Chunk]
    ) -> None:
        """Claims that give a role to the wrong party, or apply a rule a later document narrowed to other
        people, are replaced by the checker's correction; the corrections then pass the support check again
        and are removed if they fail it. If the check itself fails, the answer is left as it is."""
        items: list[PlanStep | NotAllowed] = [*response.plan, *response.not_allowed]
        if not items:
            return
        blocks = []
        for i, it in enumerate(items, 1):
            claim = it.step if isinstance(it, PlanStep) else f"Not allowed: {it.what} Alternative: {it.alternative}"
            quotes = "\n".join(
                f'   - {c.document} p.{c.page} [{self._manifest.annotation(c.document)}]: "{c.quote}"' for c in it.citations
            )
            blocks.append(f"{i}. CLAIM: {claim}\n   QUOTES:\n{quotes}")
        user = f"Scenario:\n{scenario}\n\n" + "\n\n".join(blocks)
        try:
            verdicts = await self._call_json("verify", PARTY_CHECK_SYSTEM, user, _PartyVerdicts, ledger, VERIFY_MAX_TOKENS)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "party_check_failed", "reason": type(exc).__name__})
            return
        corrected_plan: list[PlanStep] = []
        corrected_na: list[NotAllowed] = []
        replaced: set[int] = set()
        for v in verdicts.results:
            if not (v.mismatch and v.corrected.strip() and 1 <= v.id <= len(items)):
                continue
            it = items[v.id - 1]
            text = v.corrected.strip()
            if isinstance(it, PlanStep):
                corrected_plan.append(PlanStep(step=text, why=it.why, citations=it.citations))
            else:
                m = re.match(r"(?:Not allowed:\s*)?(.*?)\s*Alternative:\s*(.*)", text, re.S)
                if not m:
                    continue
                corrected_na.append(NotAllowed(what=m.group(1).strip(), alternative=m.group(2).strip(), citations=it.citations))
            replaced.add(id(it))
            dropped.append({"kind": "party_corrected", "claim": text, "problem": v.problem})
        if not replaced:
            return
        kept_plan, kept_na, rejected = await self._judge_support(
            corrected_plan, corrected_na, dropped, ledger, scenario=scenario, sources=sources, keep_on_error=False
        )
        for item in rejected:
            dropped.append({"kind": "party_correction_rejected", "claim": item.step if isinstance(item, PlanStep) else item.what})
        fixed_plan, fixed_na = iter(corrected_plan), iter(corrected_na)
        keep_p, keep_n = {id(x) for x in kept_plan}, {id(x) for x in kept_na}
        new_plan = []
        for s in response.plan:
            if id(s) not in replaced:
                new_plan.append(s)
            elif id(c := next(fixed_plan)) in keep_p:
                new_plan.append(c)
        new_na = []
        for n in response.not_allowed:
            if id(n) not in replaced:
                new_na.append(n)
            elif (c := next(fixed_na, None)) is not None and id(c) in keep_n:
                new_na.append(c)
        response.plan, response.not_allowed = new_plan, new_na

    async def _filter_open_questions(self, response: PlanResponse, dropped: list[dict], ledger: RequestBudget, scenario: str) -> None:
        """Keep only open questions where the rules are silent or contradict each other; questions that ask
        for referenced forms, values the rules leave to a named party, facts about the scenario, or business
        terms are removed. If the check fails, every question is kept."""
        qs = response.open_questions
        if not qs:
            return
        plan = "\n".join(f"- {s.step}" for s in response.plan) or "- (none)"
        na = "\n".join(f"- {n.what} -> {n.alternative}" for n in response.not_allowed) or "- (none)"
        listed = "\n".join(f"{i}. QUESTION: {q.question}\n   REASON: {q.why_unclear}" for i, q in enumerate(qs, 1))
        user = f"Scenario:\n{scenario}\n\nPLAN:\n{plan}\n\nNOT ALLOWED:\n{na}\n\nOPEN QUESTIONS:\n{listed}"
        try:
            types = await self._call_json("verify", OPEN_FILTER_SYSTEM, user, _QuestionTypes, ledger, VERIFY_MAX_TOKENS)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "open_question_filter_failed", "reason": type(exc).__name__})
            return
        by_id = {r.id: r.type.strip().lower() for r in types.results}
        kept = []
        for i, q in enumerate(qs, 1):
            kind = by_id.get(i, "gap")
            if kind == "gap":
                kept.append(q)
            else:
                dropped.append({"kind": "open_question_removed", "type": kind, "question": q.question})
        response.open_questions = kept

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
            verdicts = {v.id: v for v in (await self._call_json("verify", RESOLVE_SYSTEM, user, _Resolutions, ledger, VERIFY_MAX_TOKENS)).results}
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "resolve_failed", "reason": type(exc).__name__})
            log.warning("open-question check skipped (%s: %s); open questions returned as drafted", type(exc).__name__, exc)
            verdicts = {}
        by_label = {label: c for label, c in labelled.values()}

        def citation(v: _Resolution | None, question: str) -> Citation | None:
            if v is None or not v.settled:
                return None
            c = by_label.get(v.source.strip().strip("[]").upper())
            if c is None or not _passage_names_subject(v.subject, question, c.text):
                # A passage that never names what the question is about (e.g. a general definition
                # for a question about a specific tool) cannot settle it.
                dropped.append({"kind": "question_settle_rejected", "question": question, "reason": "subject not in passage"})
                return None
            if (hit := locate_quote(v.quote, c.text)):
                return Citation(document=c.doc, page=c.page_at(hit[1]), quote=hit[0])
            return None

        still_open: list[OpenQuestion] = []
        settled_pairs: list[tuple[PlanStep, OpenQuestion]] = []
        for n, item in enumerate(items, start=1):
            verdict = verdicts.get(n)
            cit = citation(verdict, item.question)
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
            limit = max_tokens
            for attempt in range(2):
                # The gateway enforces limits, retries, fallback and the cost caps (before the call).
                resp = await self._gateway.complete(step, system, prompt, limit, ledger, skip=set(failed))
                try:
                    return shape.model_validate(extract_json_object(resp.text))
                except (ValueError, ValidationError) as exc:
                    log.warning("%s: invalid JSON from %s (attempt %d): %s", step, resp.model_id, attempt + 1, exc)
                    if resp.output_tokens >= 0.95 * limit:
                        # Cut off at the length limit: the same request would be cut off again. Ask for a
                        # shorter answer with half the output allowance, so the retry's worst-case cost
                        # (reserved before the call) still fits the request cap after a full-length attempt.
                        limit = max_tokens // 2
                        prompt = (
                            f"{user}\n\nYour previous answer was cut off at the length limit. Return a shorter "
                            "answer: merge related items, keep one short quote per citation, and return only "
                            "the JSON object."
                        )
                    else:
                        prompt = (
                            f"{user}\n\nYour previous answer was not valid JSON for the required shape "
                            f"({str(exc)[:300]}). Return only the JSON object."
                        )
            failed.append(resp.model_id)
            if not any(m.id not in failed and self._gateway.usable(m) for m in self._gateway.chain(step)):
                raise ModelOutputError(f"{step}: no model returned valid JSON (tried {failed})")


_SOURCE_LABEL_RE = re.compile(r"\bS(\d{1,3})\b")
_FILENAME_RE = re.compile(r"\b\d{2}_[A-Za-z]+_[\w.-]+?\.(?:pdf|docx)\b")


# Who a party registers or is empanelled with. Names for the same body are grouped.
_PARTY_NAMES = {
    "exchange": r"stock exchanges?|exchanges?|nse|bse",
    "broker": r"stock ?brokers?|brokers?|trading members?",
    "SEBI": r"sebi",
}
_REGISTERED_WITH_RE = re.compile(
    r"\b(?:register\w*|empanel+\w*)\b[^.;]{0,60}?\bwith (?:the |a |an |each |all |every |relevant |concerned |respective )*"
    r"(" + "|".join(_PARTY_NAMES.values()) + r")\b",
    re.I | re.S,
)


def _party(name: str) -> str | None:
    return next((k for k, pat in _PARTY_NAMES.items() if re.fullmatch(pat, name.strip(), re.I)), None)


def fix_registration_parties(response: PlanResponse, chunks_of_page, dropped: list[dict]) -> None:
    """A claim that a party registers or is empanelled with X, where its cited pages name only other bodies
    for that relation, is corrected to the body the pages name, and that page's sentence is added as a quote.

    `chunks_of_page(document, page)` returns the passages printed on that page. Only a contradiction counts:
    if the cited pages name nobody for the relation, the claim is left alone."""

    def check(text: str, cits: list[Citation]) -> tuple[str, list[Citation]] | None:
        claimed = [(m, _party(m.group(1))) for m in _REGISTERED_WITH_RE.finditer(text)]
        claimed = [(m, p) for m, p in claimed if p]
        if not claimed:
            return None
        found: dict[str, Citation] = {}
        for c in cits:
            for ch in chunks_of_page(c.document, c.page):
                for m in _REGISTERED_WITH_RE.finditer(ch.text):
                    p = _party(m.group(1))
                    if p and p not in found:
                        start = max(ch.text.rfind(".", 0, m.start()), ch.text.rfind("\n", 0, m.start())) + 1
                        quote = ch.text[start:m.end()].strip()
                        found[p] = Citation(document=ch.doc, page=ch.page_at(start), quote=quote)
        wrong = [(m, p) for m, p in claimed if p not in found]
        if not found or not wrong:
            return None
        right = next(iter(found))
        for m, _ in sorted(wrong, key=lambda x: x[0].start(1), reverse=True):
            text = text[: m.start(1)] + ("SEBI" if right == "SEBI" else right) + text[m.end(1):]
        return text, [*cits, found[right]]

    for s in response.plan:
        if fixed := check(s.step, s.citations):
            dropped.append({"kind": "party_corrected", "claim": s.step, "to": fixed[0]})
            s.step, s.citations = fixed
    for n in response.not_allowed:
        if fixed := check(f"{n.what} || {n.alternative}", n.citations):
            dropped.append({"kind": "party_corrected", "claim": f"Not allowed: {n.what}", "to": fixed[0]})
            what, _, alternative = fixed[0].partition(" || ")
            n.what, n.alternative, n.citations = what, alternative, fixed[1]


def short_document_name(filename: str) -> str:
    """"03_NSE_2025-05-05_Implementation-Standards.pdf" -> "NSE Implementation Standards".

    Same rule as describeDocument in frontend/src/lib/format.ts, so answers and the web UI agree."""
    parts = re.sub(r"^\d+_", "", pathlib.Path(filename).stem).split("_")
    issuer = parts.pop(0) if len(parts) > 1 and re.fullmatch(r"[A-Z]{2,6}", parts[0]) else None
    dates = [i for i, p in enumerate(parts) if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", p)]
    if dates:
        del parts[dates[0]]
    title = " ".join(parts).replace("-", " ")
    return f"{issuer} {title}" if issuer else title


def name_source_labels(response: PlanResponse, sources: Sequence[Chunk], manifest: Manifest) -> None:
    """Replace the draft's source labels (S1, S2…) and raw file names left in free text with short document names.

    The labels exist only inside the prompt; a reader of the answer cannot resolve them."""

    def name(m: re.Match[str]) -> str:
        i = int(m.group(1))
        if not 1 <= i <= len(sources):
            return m.group(0)
        c = sources[i - 1]
        return f"{short_document_name(c.doc)}, p. {c.page}"

    def sub(text: str) -> str:
        text = _FILENAME_RE.sub(lambda m: short_document_name(m.group(0)), text)
        return _SOURCE_LABEL_RE.sub(name, text)

    for s in response.plan:
        s.step, s.why = sub(s.step), sub(s.why)
    for n in response.not_allowed:
        n.what, n.alternative = sub(n.what), sub(n.alternative)
    for q in response.open_questions:
        q.question, q.why_unclear = sub(q.question), sub(q.why_unclear)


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
