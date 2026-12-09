"""decompose (LLM) -> retrieve (local) -> plan (LLM) -> verify (code)."""

import asyncio
from dataclasses import dataclass, field
import json
import logging
import time

from pydantic import BaseModel, ValidationError

from compliance_planner.index import Chunk, Index
from compliance_planner.llm import LLMClient, ModelConfig, extract_json_object
from compliance_planner.precedence import Manifest
from compliance_planner.schemas import (
    Citation,
    Decomposition,
    DraftCitation,
    DraftPlan,
    ModelUse,
    NotAllowed,
    PlanResponse,
    PlanStep,
    Usage,
)
from compliance_planner.verify import match_quote

log = logging.getLogger(__name__)

STEPS = ("decompose", "plan")

PER_QUERY_K = 6
MAX_SOURCES = 18
CONTEXT_CHAR_BUDGET = 30_000  # ~8k tokens; leaves room for output in a 16k window


class BudgetExceeded(Exception):
    pass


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
4. plan: the concrete steps and conditions needed to do the scenario compliantly.
5. not_allowed: anything in the scenario the rules forbid, with the nearest allowed alternative.
6. open_questions: points the sources do not settle, and why.

Return only JSON with this shape:
{"plan": [{"step": "...", "why": "...", "citations": [{"source": "S1", "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [{"source": "S2", "quote": "..."}]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}]}"""


@dataclass
class _Ledger:
    cap_usd: float
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    models: list[ModelUse] = field(default_factory=list)

    def check(self) -> None:
        # Phase 1: checked before each call, so one call can overshoot the cap. Pre-call cost
        # estimation (never overspend) comes with the optimisation phase.
        if self.cost_usd > 0 and self.cost_usd >= self.cap_usd:
            raise BudgetExceeded(f"request cost ${self.cost_usd:.4f} reached the cap ${self.cap_usd:.4f}")


@dataclass
class PlanResult:
    response: PlanResponse
    sources: list[Chunk]
    dropped: list[dict]  # claims removed by verification, for inspection


class Planner:
    def __init__(
        self,
        index: Index,
        manifest: Manifest,
        llm: LLMClient,
        models_by_step: dict[str, ModelConfig],
    ) -> None:
        missing = set(STEPS) - set(models_by_step)
        if missing:
            raise ValueError(f"no model configured for steps: {sorted(missing)}")
        self._index = index
        self._manifest = manifest
        self._llm = llm
        self._models = models_by_step
        self._allowed_docs = {d for d in manifest.docs if manifest.in_force(d)}

    async def run(self, scenario: str, max_cost_usd: float) -> PlanResult:
        started = time.perf_counter()
        ledger = _Ledger(cap_usd=max_cost_usd)

        queries = await self.decompose(scenario, ledger)
        sources = await asyncio.to_thread(self.retrieve, queries)  # CPU work off the event loop

        user = (
            f"Today's date: {self._manifest.as_of}\n\nScenario:\n{scenario}\n\n"
            f"SOURCES:\n{self._format_sources(sources)}"
        )
        draft = await self._call_json("plan", PLAN_SYSTEM, user, DraftPlan, ledger, 6144)

        response, dropped = self._verify(draft, sources)
        response.usage = Usage(
            cost_usd=round(ledger.cost_usd, 6),
            input_tokens=ledger.input_tokens,
            output_tokens=ledger.output_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            models=ledger.models,
        )
        return PlanResult(response=response, sources=sources, dropped=dropped)

    # ---- steps ---------------------------------------------------------------------------------
    async def decompose(self, scenario: str, ledger: "_Ledger | None" = None) -> list[str]:
        """Scenario -> search queries (the scenario itself is always the first query)."""
        ledger = ledger or _Ledger(cap_usd=float("inf"))
        decomposition = await self._call_json(
            "decompose", DECOMPOSE_SYSTEM, f"Scenario:\n{scenario}", Decomposition, ledger, 1024
        )
        return [scenario, *decomposition.queries]

    def retrieve(self, queries: list[str]) -> list[Chunk]:
        picked: dict[str, Chunk] = {}
        for q in queries:
            for c in self._index.search(q, self._allowed_docs, k=PER_QUERY_K):
                picked.setdefault(c.id, c)

        # For every source from an amended document, pull the closest passage of each amending
        # document so the model sees both sides of the change.
        for c in list(picked.values()):
            for a in self._manifest.docs[c.doc].amended_by:
                qv = self._index.embed_query(c.text[:1000])
                for extra in self._index.nearest_in_doc(a.by, qv, k=1):
                    picked.setdefault(extra.id, extra)

        chosen: list[Chunk] = []
        used = 0
        for c in picked.values():
            if len(chosen) >= MAX_SOURCES or used + len(c.text) > CONTEXT_CHAR_BUDGET:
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

        def resolve(cits: list[DraftCitation]) -> list[Citation]:
            out = []
            for cit in cits:
                chunk = by_label.get(cit.source.strip().strip("[]").upper())
                span = match_quote(cit.quote, chunk.text) if chunk else None
                if chunk and span:
                    out.append(Citation(document=chunk.doc, page=chunk.page, quote=span))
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

    # ---- LLM helper ----------------------------------------------------------------------------
    async def _call_json(
        self,
        step: str,
        system: str,
        user: str,
        shape: type[BaseModel],
        ledger: _Ledger,
        max_tokens: int,
    ):
        model = self._models[step]
        prompt = user
        for attempt in range(2):
            ledger.check()
            resp = await self._llm.complete(model, system, prompt, max_tokens=max_tokens)
            ledger.cost_usd += resp.cost_usd
            ledger.input_tokens += resp.input_tokens
            ledger.output_tokens += resp.output_tokens
            ledger.models.append(ModelUse(step=step, model=model.id))
            try:
                return shape.model_validate(extract_json_object(resp.text))
            except (ValueError, ValidationError) as exc:
                log.warning("%s: invalid JSON from %s (attempt %d): %s", step, model.id, attempt + 1, exc)
                prompt = (
                    f"{user}\n\nYour previous answer was not valid JSON for the required shape "
                    f"({str(exc)[:300]}). Return only the JSON object."
                )
        raise ModelOutputError(f"{step}: model {model.id} did not return valid JSON")


def models_for_steps(models: list[ModelConfig], model_id: str | None) -> dict[str, ModelConfig]:
    """Phase 1: one model for every step (first configured, or MODEL_ID)."""
    if not models:
        raise ValueError("no models configured")
    by_id = {m.id: m for m in models}
    if model_id and model_id not in by_id:
        raise ValueError(f"MODEL_ID={model_id!r} is not in models.yaml ({sorted(by_id)})")
    chosen = by_id[model_id] if model_id else models[0]
    return {step: chosen for step in STEPS}


def dump_result(result: PlanResult) -> str:
    return json.dumps(result.response.model_dump(), indent=2, ensure_ascii=False)
