"""decompose (LLM) -> retrieve (local, optional rerank) -> plan (LLM) -> verify (code quote check + LLM support check)."""

import asyncio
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
SCENARIO_QUERY_WEIGHT = 2.0  # the scenario itself counts twice against each generated query
MAX_SOURCES = 40  # upper bound on passages; the character budget below is what normally decides
SOURCE_CHAR_BUDGET = 18_000  # text given to the draft model (~4.5k tokens)


__all__ = ["BudgetExceeded", "Gateway", "ModelOutputError", "Planner", "PlanResult", "chains_for_steps"]


class ModelOutputError(Exception):
    """The model did not return valid JSON for the expected shape, even after one repair attempt."""


DECOMPOSE_SYSTEM = """You prepare search queries over Indian SEBI and NSE regulatory documents on \
algorithmic trading, API trading, algo providers, research analysts and stock brokers.

Given a business scenario, list 3 to 6 short search queries that together find every rule that \
decides whether and how the scenario can be done. Cover: who the actors are and what registration \
or empanelment each needs; each activity in the scenario; what is prohibited; technical controls \
(API keys, static IP, order tagging, algo registration); client-facing obligations.

Return only JSON: {"queries": ["...", "..."]}"""

PLAN_SYSTEM = """You are a compliance planner for Indian securities rules (SEBI and NSE). You are \
given a business scenario and numbered SOURCES. Each source shows its document, page and a \
precedence note.

Rules:
1. Use ONLY the sources. Never use outside knowledge. If the sources do not settle a point, put it \
in open_questions instead of guessing.
2. Every plan step and every not_allowed item must cite at least one source, using its label \
(e.g. "S3") and a short quote (one sentence or less) copied word for word from that source.
3. Precedence: a superseding or amending document prevails over the document it amends; a FAQ \
is lower authority than the circulars; regulations prevail over circulars. When sources conflict, \
follow the prevailing one and say in "why" which document you relied on.
4. plan: the concrete steps and conditions needed to do the scenario compliantly. Put first the \
requirements that decide this scenario: who must register or be empanelled and with whom, \
eligibility criteria, thresholds, deadlines, amounts and penalties, each with the exact numbers \
and dates from the sources. Then add the other requirements in the sources that apply. Apply a rule \
only to the actor it is written for (a client running its own algo, an algo provider, a broker); \
when a newer source narrows an older one, follow the newer one.
5. not_allowed: anything in the scenario the rules forbid, with the nearest allowed alternative.
6. open_questions: only a point that decides this scenario and that the sources leave open. In \
why_unclear, say what the sources state on the point and what they leave out. Do not ask about forms, \
fees, timelines, later circulars or other details the scenario did not ask for, and never ask about a \
point that a source settles or that your plan states. If the sources settle the scenario, return an \
empty list.

Return only JSON with this shape:
{"plan": [{"step": "...", "why": "...", "citations": [{"source": "S1", "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [{"source": "S2", "quote": "..."}]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}]}"""


SUPPORT_SYSTEM = """You check a compliance answer against its sources. For each numbered claim you \
get the claim and the exact text quoted from the cited document. Decide whether the quoted text \
supports the claim: it must state it or directly imply it. Related-but-different content, or a \
claim that adds conditions, numbers or dates the quote does not contain, is not supported.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""

RESOLVE_SYSTEM = """You check items from a compliance answer against passages of Indian SEBI and NSE \
regulatory documents. Each numbered item is a CLAIM or a QUESTION and names the passages found for it.

CLAIM: a requirement or prohibition the answer wants to state. It is settled only if one of its \
passages states it or directly implies it. A passage on a related point does not count, and neither \
does a claim with conditions, numbers or dates the passage does not contain.
QUESTION: a point the answer says the documents leave open. It is settled only if one of its \
passages directly answers it. A passage that only touches the topic does not count.

For a settled item give the passage label, a quote of one sentence or less copied word for word from \
that passage and, for a QUESTION, the answer in one sentence that states the rule with its numbers.
Return only JSON: {"results": [{"id": 1, "settled": true, "source": "P2", "quote": "...", "answer": "..."}, \
{"id": 2, "settled": false}]}"""

RESOLVE_PASSAGES = 3  # passages searched for each rejected claim and each open question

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
        # Identifies who writes the search queries, so saved benchmark queries are not reused across models or prompts.
        self.decompose_fingerprint = fingerprint({"prompt": DECOMPOSE_SYSTEM, "model": self.chains["decompose"][0]})
        self.config_fingerprint = fingerprint(
            {
                "prompts": [DECOMPOSE_SYSTEM, PLAN_SYSTEM, SUPPORT_SYSTEM, RESOLVE_SYSTEM],
                "models": {
                    s: [[m.id, m.api, m.base_url, m.model, m.sampling(), m.extra_body] for m in gateway.chain(s)] for s in STEPS
                },
                "retrieval": [PER_QUERY_K, SCENARIO_QUERY_WEIGHT, max_sources, SOURCE_CHAR_BUDGET],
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
            draft = await self._call_json("plan", PLAN_SYSTEM, user, DraftPlan, ledger, 6144)

            response, dropped = self._verify(draft, sources)
            rejected = await self._check_support(response, dropped, ledger)
            await self._resolve(response, rejected, dropped, ledger)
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
            "decompose", DECOMPOSE_SYSTEM, f"Scenario:\n{scenario}", Decomposition, ledger, 1024
        )
        return [scenario, *decomposition.queries]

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
                score[c.id] = score.get(c.id, 0.0) + weight / (60 + rank + 1)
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

    def _format_sources(self, sources: list[Chunk]) -> str:
        blocks = []
        for i, c in enumerate(sources, start=1):
            pages = f"pages {c.page}-{c.pages[-1]}" if c.page_starts else f"page {c.page}"
            header = f"[S{i}] {c.doc}, {pages} | {self._manifest.annotation(c.doc)}"
            blocks.append(f"{header}\n{c.text.strip()}")
        return "\n\n".join(blocks)

    def _verify(self, draft: DraftPlan, sources: list[Chunk]) -> tuple[PlanResponse, list[dict]]:
        by_label = {f"S{i}": c for i, c in enumerate(sources, start=1)}
        dropped: list[dict] = []

        def locate(cit: DraftCitation) -> tuple[Chunk, tuple[str, int]] | None:
            cited = by_label.get(cit.source.strip().strip("[]").upper())
            if cited and (hit := locate_quote(cit.quote, cited.text)):
                return cited, hit
            # The quote may be real but attributed to the wrong label: repair it if exactly
            # one other source contains it (an ambiguous match is not guessed).
            found = [(c, h) for c in sources if c is not cited and (h := locate_quote(cit.quote, c.text))]
            if len(found) == 1:
                dropped.append({"kind": "label_repaired", "source": cit.source, "to": found[0][0].id})
                return found[0]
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

    async def _check_support(
        self, response: PlanResponse, dropped: list[dict], ledger: RequestBudget
    ) -> list[PlanStep | NotAllowed]:
        """Ask the verify model whether each surviving quote supports its claim.

        Claims it rejects are taken out of the answer and returned, for `_resolve` to look for
        better support. If the verifier itself fails to return a usable verdict, claims are kept
        (the code check already guarantees the quotes are real).
        """
        claims = [(p.step, p.citations) for p in response.plan] + [
            (f"Not allowed: {n.what}", n.citations) for n in response.not_allowed
        ]
        if not claims:
            return []
        text = "\n\n".join(
            f"{i}. CLAIM: {claim}\n   QUOTED: " + " | ".join(f'"{c.quote}" ({c.document}, p.{c.page})' for c in cits)
            for i, (claim, cits) in enumerate(claims, start=1)
        )
        try:
            verdicts = await self._call_json("verify", SUPPORT_SYSTEM, text, _Verdicts, ledger, 2048)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "support_check_failed", "reason": type(exc).__name__})
            return []
        unsupported = {v.id for v in verdicts.results if not v.supported}

        rejected: list[PlanStep | NotAllowed] = []
        kept_plan = []
        for i, p in enumerate(response.plan, start=1):
            (rejected if i in unsupported else kept_plan).append(p)
        kept_na = []
        for j, n in enumerate(response.not_allowed, start=len(response.plan) + 1):
            (rejected if j in unsupported else kept_na).append(n)
        response.plan, response.not_allowed = kept_plan, kept_na
        return rejected

    async def _resolve(
        self, response: PlanResponse, rejected: list[PlanStep | NotAllowed], dropped: list[dict], ledger: RequestBudget
    ) -> None:
        """Check rejected claims and drafted open questions against the documents themselves.

        Code searches the index for each item and the verify model says whether a passage settles
        it, with a quote that is then matched in code. A rejected claim comes back with the new
        citation or is dropped; it is never shown as an open question. An open question the
        documents answer becomes a cited step. Only questions no passage settles stay open.
        """
        response.open_questions = [q for q in response.open_questions if q.question.strip() and q.why_unclear.strip()]
        items: list[PlanStep | NotAllowed | OpenQuestion] = [*rejected, *response.open_questions]
        if not items:
            return

        def text_of(item: PlanStep | NotAllowed | OpenQuestion) -> str:
            if isinstance(item, OpenQuestion):
                return item.question
            return item.step if isinstance(item, PlanStep) else f"Not allowed: {item.what}"

        def search_all() -> list[list[Chunk]]:
            return [self._index.search(text_of(item), self._allowed_docs, k=RESOLVE_PASSAGES) for item in items]

        labelled: dict[str, tuple[str, Chunk]] = {}  # chunk id -> (label, chunk)
        blocks = []
        for n, (item, chunks) in enumerate(zip(items, await asyncio.to_thread(search_all)), start=1):
            labels = [labelled.setdefault(c.id, (f"P{len(labelled) + 1}", c))[0] for c in chunks]
            kind = "QUESTION" if isinstance(item, OpenQuestion) else "CLAIM"
            blocks.append(f"{n}. {kind}: {text_of(item)}\n   PASSAGES: {', '.join(labels) or 'none'}")
        passages = "\n\n".join(
            f"[{label}] {c.doc}, {f'pages {c.page}-{c.pages[-1]}' if c.page_starts else f'page {c.page}'}"
            f" | {self._manifest.annotation(c.doc)}\n{c.text.strip()}"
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
        for n, item in enumerate(items, start=1):
            verdict = verdicts.get(n)
            cit = citation(verdict)
            if isinstance(item, OpenQuestion):
                if cit is not None and verdict is not None and verdict.answer.strip():
                    response.plan.append(
                        PlanStep(step=verdict.answer.strip(), why=f"Settles a point first raised as open: {item.question}", citations=[cit])
                    )
                    dropped.append({"kind": "question_settled", "question": item.question})
                else:
                    still_open.append(item)
            elif cit is not None:
                item.citations = [cit]
                (response.plan if isinstance(item, PlanStep) else response.not_allowed).append(item)
                dropped.append({"kind": "claim_recited", "claim": text_of(item)})
            else:
                dropped.append({"kind": "claim_rejected", "claim": text_of(item)})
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
