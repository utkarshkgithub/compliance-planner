import asyncio
import json
import pathlib

import httpx
import pytest

from compliance_planner.index import Chunk
from compliance_planner.llm import LLMResponse, ModelConfig
from compliance_planner.llm.budget import RequestBudget
from compliance_planner.llm.gateway import Gateway
from compliance_planner.pipeline import STEPS, Planner
from compliance_planner.precedence import load_manifest
from compliance_planner.rerank import RerankConfig, Reranker

MANIFEST = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml")
DOC = "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"
CHUNKS = [Chunk(f"05:p{i}:c0", DOC, i, f"p{i}", f"passage {i} " + "x" * 50) for i in range(1, 7)]
CFG = ModelConfig("fake", "openai", "http://x/v1", "", "m", 1.0, 2.0, 60, 100_000)


class PoolIndex:
    def search(self, query, allowed_docs, k=8, pool=50):
        return CHUNKS[:k]

    def embed_query(self, query):
        return [0.0]

    def nearest_in_doc(self, doc, query_vec, k=2):
        return []


class NoLLM:
    async def complete(self, cfg, system, user, max_tokens=2048):
        return LLMResponse("{}", 1, 1, cfg.id, 0.0, 1)


def _reranker(handler, **cfg) -> Reranker:
    return Reranker(RerankConfig(api_key_env="", **cfg), transport=httpx.MockTransport(handler))


def _planner(reranker, max_sources=3) -> Planner:
    gateway = Gateway({CFG.id: CFG}, {s: [CFG.id] for s in STEPS}, NoLLM())
    return Planner(PoolIndex(), MANIFEST, gateway, reranker=reranker, max_sources=max_sources)  # type: ignore[arg-type]


def _ok(order, tokens=1000):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["return_documents"] is False and len(body["documents"]) == 6
        return httpx.Response(200, json={"results": [{"index": i, "relevance_score": 1.0} for i in order], "usage": {"total_tokens": tokens}})

    return handler


def test_reranked_order_is_applied_capped_and_charged() -> None:
    planner = _planner(_reranker(_ok([4, 2, 0, 1, 3, 5]), price_per_million_tokens=10.0))
    ledger = RequestBudget(cap_usd=1.0)
    chosen = asyncio.run(planner.select_sources("scenario", ["q1", "q2"], ledger))
    assert [c.page for c in chosen] == [5, 3, 1]
    assert ledger.spent_usd == pytest.approx(0.01)
    assert ledger.calls == [("rerank", "jina-reranker-v3.5")]
    assert planner.rerank_stats == {"reranked": 1, "fell_back": 0}


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500, text="boom"),
        lambda request: httpx.Response(200, json={"results": [{"index": 99}]}),
        lambda request: httpx.Response(200, text="not json"),
    ],
)
def test_bad_rerank_response_falls_back_to_plain_retrieval(handler) -> None:
    planner = _planner(_reranker(handler))
    ledger = RequestBudget(cap_usd=1.0)
    chosen = asyncio.run(planner.select_sources("scenario", ["q1"], ledger))
    assert [c.page for c in chosen] == [1, 2, 3]
    assert ledger.spent_usd == 0.0 and ledger.reserved_usd == 0.0
    assert planner.rerank_stats == {"reranked": 0, "fell_back": 1}


def test_timeout_falls_back() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    chosen = asyncio.run(_planner(_reranker(handler)).select_sources("scenario", ["q1"]))
    assert [c.page for c in chosen] == [1, 2, 3]


def test_request_cap_too_small_falls_back_without_calling() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("reranker must not be called")

    planner = _planner(_reranker(handler, price_per_million_tokens=1_000_000.0))
    chosen = asyncio.run(planner.select_sources("scenario", ["q1"], RequestBudget(cap_usd=0.001)))
    assert [c.page for c in chosen] == [1, 2, 3]


def test_inactive_without_key(monkeypatch) -> None:
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    assert not RerankConfig().active
    assert not RerankConfig(model="", api_key_env="").active
    monkeypatch.setenv("JINA_API_KEY", "k")
    assert RerankConfig().active

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        return _ok([0, 1, 2, 3, 4, 5])(request)

    reranker = Reranker(RerankConfig(), transport=httpx.MockTransport(handler))
    assert asyncio.run(reranker.rerank("q", [c.text for c in CHUNKS])).order == [0, 1, 2, 3, 4, 5]


def test_fingerprint_depends_on_rerank_and_source_limit() -> None:
    plain = _planner(None)
    assert plain.config_fingerprint != _planner(_reranker(_ok([0]))).config_fingerprint
    assert plain.config_fingerprint != _planner(None, max_sources=5).config_fingerprint
