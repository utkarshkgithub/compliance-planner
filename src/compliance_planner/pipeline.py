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
from compliance_planner.verify import match_quote

log = logging.getLogger(__name__)

STEPS = ("decompose", "plan", "verify")

PER_QUERY_K = 6
MAX_SOURCES = 18
CONTEXT_CHAR_BUDGET = 30_000  # ~8k tokens; leaves room for output in a 16k window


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
and dates from the sources. Then add the other requirements in the sources that apply.
5. not_allowed: anything in the scenario the rules forbid, with the nearest allowed alternative.
6. open_questions: points the sources do not settle, and why.

Return only JSON with this shape:
{"plan": [{"step": "...", "why": "...", "citations": [{"source": "S1", "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [{"source": "S2", "quote": "..."}]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}]}"""


SUPPORT_SYSTEM = """You check a compliance answer against its sources. For each numbered claim you \
get the claim and the exact text quoted from the cited document. Decide whether the quoted text \
supports the claim: it must state it or directly imply it. Related-but-different content, or a \
claim that adds conditions, numbers or dates the quote does not contain, is not supported.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""

NO_SUPPORTED_PLAN = OpenQuestion(
    question="Can a compliant plan for this scenario be established from the documents?",
    why_unclear=(
        "None of the drafted steps could be backed by text in the retrieved documents, so no plan is "
        "given rather than an unsupported one."
    ),
)


class _Verdict(BaseModel):
    id: int
    supported: bool


class _Verdicts(BaseModel):
    results: list[_Verdict]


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
                "prompts": [DECOMPOSE_SYSTEM, PLAN_SYSTEM, SUPPORT_SYSTEM],
                "models": {
                    s: [[m.id, m.api, m.base_url, m.model, m.sampling(), m.extra_body] for m in gateway.chain(s)] for s in STEPS
                },
                "retrieval": [PER_QUERY_K, max_sources, CONTEXT_CHAR_BUDGET],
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
            await self._check_support(response, dropped, ledger)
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
            if used + len(c.text) > CONTEXT_CHAR_BUDGET:
                continue
            chosen.append(c)
            used += len(c.text)
        return sorted(chosen, key=lambda c: self._manifest.uncertain(c.doc))

    def retrieve(self, queries: list[str]) -> list[Chunk]:
        per_query = [self._index.search(q, self._allowed_docs, k=PER_QUERY_K) for q in queries]
        hits: dict[str, Chunk] = {}
        for rank in range(PER_QUERY_K):
            for results in per_query:
                if rank < len(results):
                    hits.setdefault(results[rank].id, results[rank])

        # For every source from an amended document, pull the closest passage of each amending
        # document (if in force as of `manifest.as_of`) so the model sees both sides of the change.
        picked: dict[str, Chunk] = {}
        for c in hits.values():
            picked.setdefault(c.id, c)
            for a in self._manifest.docs[c.doc].amended_by:
                if a.by not in self._allowed_docs:
                    continue
                qv = self._index.embed_query(c.text[:1000])
                for extra in self._index.nearest_in_doc(a.by, qv, k=1):
                    picked.setdefault(extra.id, extra)

        # Documents of uncertain status fill remaining slots only after everything else.
        ordered = sorted(picked.values(), key=lambda c: self._manifest.uncertain(c.doc))
        chosen: list[Chunk] = []
        used = 0
        for c in ordered:
            if len(chosen) >= self._max_sources or used + len(c.text) > CONTEXT_CHAR_BUDGET:
                continue
            chosen.append(c)
            used += len(c.text)
        return chosen

    def _format_sources(self, sources: list[Chunk]) -> str:
        blocks = []
        for i, c in enumerate(sources, start=1):
            header = f"[S{i}] {c.doc}, page {c.page} | {self._manifest.annotation(c.doc)}"
            blocks.append(f"{header}\n{c.text.strip()}")
        return "\n\n".join(blocks)

    def _verify(self, draft: DraftPlan, sources: list[Chunk]) -> tuple[PlanResponse, list[dict]]:
        by_label = {f"S{i}": c for i, c in enumerate(sources, start=1)}
        dropped: list[dict] = []

        def locate(cit: DraftCitation) -> tuple[Chunk, str] | None:
            cited = by_label.get(cit.source.strip().strip("[]").upper())
            if cited and (span := match_quote(cit.quote, cited.text)):
                return cited, span
            # The quote may be real but attributed to the wrong label: repair it if exactly
            # one other source contains it (an ambiguous match is not guessed).
            found = [(c, sp) for c in sources if c is not cited and (sp := match_quote(cit.quote, c.text))]
            if len(found) == 1:
                dropped.append({"kind": "label_repaired", "source": cit.source, "to": found[0][0].id})
                return found[0]
            return None

        def resolve(cits: list[DraftCitation]) -> list[Citation]:
            out = []
            for cit in cits:
                hit = locate(cit)
                if hit:
                    out.append(Citation(document=hit[0].doc, page=hit[0].page, quote=hit[1]))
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

    async def _check_support(self, response: PlanResponse, dropped: list[dict], ledger: RequestBudget) -> None:
        """Ask the verify model whether each surviving quote supports its claim.

        Unsupported claims are not silently deleted: they become open questions, so the user sees
        the point was raised but could not be backed. If the verifier itself fails to return a
        usable verdict, claims are kept (the code check already guarantees the quotes are real).
        """
        claims = [(p.step, p.citations) for p in response.plan] + [
            (f"Not allowed: {n.what}", n.citations) for n in response.not_allowed
        ]
        if not claims:
            return
        text = "\n\n".join(
            f"{i}. CLAIM: {claim}\n   QUOTED: " + " | ".join(f'"{c.quote}" ({c.document}, p.{c.page})' for c in cits)
            for i, (claim, cits) in enumerate(claims, start=1)
        )
        try:
            verdicts = await self._call_json("verify", SUPPORT_SYSTEM, text, _Verdicts, ledger, 2048)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            dropped.append({"kind": "support_check_failed", "reason": type(exc).__name__})
            return
        unsupported = {v.id for v in verdicts.results if not v.supported}

        def move(claim: str, cits: list[Citation]) -> None:
            where = "; ".join(f"{c.document} p.{c.page}" for c in cits)
            response.open_questions.append(
                OpenQuestion(
                    question=f"Does this apply: {claim}?",
                    why_unclear=f"The text cited for it ({where}) does not clearly state it, so it is not given as a confirmed step.",
                )
            )
            dropped.append({"kind": "moved_to_open_questions", "claim": claim})

        kept_plan = []
        for i, p in enumerate(response.plan, start=1):
            if i in unsupported:
                move(p.step, p.citations)
            else:
                kept_plan.append(p)
        kept_na = []
        for j, n in enumerate(response.not_allowed, start=len(response.plan) + 1):
            if j in unsupported:
                move(f"Not allowed: {n.what}", n.citations)
            else:
                kept_na.append(n)
        response.plan, response.not_allowed = kept_plan, kept_na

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
