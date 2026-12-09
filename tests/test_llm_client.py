import json
import httpx

from compliance_planner.graph.enricher import SemanticEdgeEnricher
from compliance_planner.llm import LLMClient, ModelConfig, extract_json_object


def test_extract_json_strips_think_and_fences() -> None:
    raw = '<think>reasoning {ignored}</think>\n```json\n{"relation": "OVERRIDES_CLAUSE", "scope": "iso"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["relation"] == "OVERRIDES_CLAUSE"


def test_openai_and_anthropic_adapters(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY", "secret-token")
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url).endswith("/chat/completions"):
            assert request.headers["Authorization"] == "Bearer secret-token"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        assert request.headers["x-api-key"] == "secret-token"
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "usage": {"input_tokens": 12, "output_tokens": 4},
            },
        )

    client = LLMClient(transport=httpx.MockTransport(handler))
    openai_cfg = ModelConfig("oa", "openai", "https://example.test/v1", "TEST_KEY", "m1", 0.1, 0.2, 60, 100000)
    anth_cfg = ModelConfig("an", "anthropic", "https://example.test/v1", "TEST_KEY", "m2", 0.1, 0.2, 60, 100000)

    r1 = client.complete(openai_cfg, "sys", "usr")
    r2 = client.complete(anth_cfg, "sys", "usr")
    assert r1.input_tokens == 10
    assert r2.output_tokens == 4
    assert seen_urls == [
        "https://example.test/v1/chat/completions",
        "https://example.test/v1/messages",
    ]


def test_semantic_edge_enricher(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY", "k")

    class _RepoStub:
        def __init__(self) -> None:
            self.saved = []

        def get_amending_doc_pairs(self):
            return [{"src_doc": "08", "dst_doc": "06", "effective_date": "2025-09-19"}]

        def get_doc_active_clauses(self, doc_id: str):
            text = (
                "Provided that the requirement of ISO 27001:2022 provisional empanelment within 3 months "
                "and half yearly VAPT reports shall replace earlier certification requirements."
            )
            return [{"clause_id": f"{doc_id}:p1:c0", "page": 1, "section_ref": "4.1", "text": text, "embedding": [0.5, 0.5]}]

        def vector_search_in_doc(self, doc_id: str, embedding: list[float], limit: int = 2):
            text = (
                "Criteria related to ISO certification 27001:2022, CMM certification, "
                "SOC1 Type 1, Type 2, and SOC2 requirements for Algo Provider empanelment."
            )
            return [{"clause_id": f"{doc_id}:p1:c0", "page": 1, "section_ref": "6", "text": text}]

        def search_in_doc(self, doc_id: str, query: str, limit: int = 2):
            return self.vector_search_in_doc(doc_id, [], limit=limit)

        def sync_clause_overrides(self, overrides):
            self.saved = overrides

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "relation": "OVERRIDES_CLAUSE",
                                    "scope": "iso_certification",
                                    "note": "Replaces CMM and SOC with provisional ISO 27001:2022",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    repo = _RepoStub()
    cfg = ModelConfig("oa", "openai", "https://example.test/v1", "TEST_KEY", "m1", 0.1, 0.2, 60, 100000)
    overrides = SemanticEdgeEnricher(repo, LLMClient(httpx.MockTransport(handler)), cfg).enrich()
    assert len(overrides) == 1
    assert overrides[0].edge_type == "OVERRIDES_CLAUSE"
    assert repo.saved == overrides
