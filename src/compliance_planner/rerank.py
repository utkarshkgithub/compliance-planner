"""Optional rerank step: a hosted cross-encoder scores retrieved passages against the scenario.

Search finds every needed page within the top 20 per query, but only 18 passages fit the prompt.
Reranking picks those 18 by relevance to the scenario itself. It is active only when an API key is
configured, and any failure returns None so the caller falls back to rank-interleaved selection.
"""

from dataclasses import dataclass
import logging
import os

import httpx

log = logging.getLogger(__name__)

MAX_PASSAGE_CHARS = 2000


@dataclass(frozen=True)
class RerankConfig:
    model: str = "jina-reranker-v3.5"
    base_url: str = "https://api.jina.ai/v1"
    api_key_env: str = "JINA_API_KEY"  # "" means the endpoint needs no key (a local gateway)
    pool_k: int = 20  # candidates taken per search query before reranking
    timeout_s: float = 10.0
    price_per_million_tokens: float = 0.05

    @property
    def active(self) -> bool:
        return bool(self.model) and (not self.api_key_env or bool(os.getenv(self.api_key_env)))

    def cost_usd(self, tokens: int) -> float:
        return tokens * self.price_per_million_tokens / 1_000_000


@dataclass(frozen=True)
class Ranking:
    order: list[int]  # indices into the passages given, best first
    tokens: int


class Reranker:
    def __init__(self, cfg: RerankConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.cfg = cfg
        self._transport = transport

    @property
    def active(self) -> bool:
        return self.cfg.active

    def estimate_tokens(self, query: str, texts: list[str]) -> int:
        return (len(query) * len(texts) + sum(min(len(t), MAX_PASSAGE_CHARS) for t in texts)) // 3

    async def rerank(self, query: str, texts: list[str]) -> Ranking | None:
        headers = {}
        if self.cfg.api_key_env:
            headers["Authorization"] = f"Bearer {os.getenv(self.cfg.api_key_env, '')}"
        payload = {
            "model": self.cfg.model,
            "query": query,
            "documents": [t[:MAX_PASSAGE_CHARS] for t in texts],
            "top_n": len(texts),
            "return_documents": False,
        }
        try:
            async with httpx.AsyncClient(transport=self._transport, follow_redirects=False) as http:
                resp = await http.post(
                    f"{self.cfg.base_url.rstrip('/')}/rerank", headers=headers, json=payload, timeout=self.cfg.timeout_s
                )
            if resp.status_code != 200:
                log.warning("rerank: %s returned %s; using unranked selection", self.cfg.model, resp.status_code)
                return None
            body = resp.json()
            order = [int(r["index"]) for r in body["results"]]
            tokens = int(body.get("usage", {}).get("total_tokens", 0))
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            log.warning("rerank: %s failed (%s); using unranked selection", self.cfg.model, type(exc).__name__)
            return None
        if sorted(set(order)) != sorted(order) or any(i < 0 or i >= len(texts) for i in order):
            log.warning("rerank: %s returned an invalid ranking; using unranked selection", self.cfg.model)
            return None
        return Ranking(order=order, tokens=tokens)
