import pathlib

from compliance_planner.graph.pipeline import IngestionPipeline
from compliance_planner.graph.repository import GraphRepository, build_fulltext_query
from compliance_planner.models.corpus import AuthorityEdge, ClauseNode, ClauseOverride, DocumentMeta


class _FakeResult:
    def __init__(self, rows: list[dict] | None = None) -> None:
        self._rows = rows or []

    def __iter__(self):
        return iter(self._rows)

    def single(self) -> dict | None:
        return self._rows[0] if self._rows else None

    def consume(self) -> None:
        return None


class _FakeTx:
    def __init__(self, calls: list[tuple[str, dict]], doc_hashes: dict[str, str], docs: list[dict]) -> None:
        self.calls = calls
        self.doc_hashes = doc_hashes
        self.docs = docs

    def run(self, cypher: str, **params: object) -> _FakeResult:
        self.calls.append((cypher, params))
        if "RETURN d.doc_id AS doc_id, d.sha256 AS sha256" in cypher:
            return _FakeResult([{"doc_id": k, "sha256": v} for k, v in self.doc_hashes.items()])
        if "RETURN d.doc_id AS doc_id," in cypher and "d.title AS title" in cypher:
            return _FakeResult(self.docs)
        if "RETURN documents, active_clauses" in cypher:
            return _FakeResult(
                [
                    {
                        "documents": 16,
                        "active_clauses": 100,
                        "deleted_pages": 54,
                        "toc_clauses": 5,
                        "ocr_patches": 8,
                        "relationships": 120,
                    }
                ]
            )
        if "db.index.vector.queryNodes" in cypher:
            return _FakeResult(
                [
                    {
                        "clause_id": "06:p1:c0",
                        "doc_id": "06",
                        "filename": "06.docx",
                        "status": "amended_in_part",
                        "page": 1,
                        "section_ref": "6",
                        "text": "ISO / CMM",
                        "score": 0.91,
                    },
                    {
                        "clause_id": "11:p64:c1",
                        "doc_id": "11",
                        "filename": "11.pdf",
                        "status": "active",
                        "page": 64,
                        "section_ref": "15.1.1.4",
                        "text": "Minimum Networth Rs. 1 Crore",
                        "score": 0.89,
                    },
                ]
            )
        if "queryNodes" in cypher:
            return _FakeResult(
                [
                    {
                        "clause_id": "06:p1:c0",
                        "doc_id": "06",
                        "filename": "06.docx",
                        "status": "amended_in_part",
                        "page": 1,
                        "section_ref": "6",
                        "text": "ISO / CMM",
                        "score": 1.2,
                    }
                ]
            )
        if "EXPAND_OVERRIDES" in cypher or "OVERRIDES_CLAUSE" in cypher:
            return _FakeResult(
                [
                    {
                        "clause_id": "08:p3:c0",
                        "doc_id": "08",
                        "filename": "08.pdf",
                        "status": "active",
                        "page": 3,
                        "section_ref": "4.1",
                        "text": "ISO 27001:2022 within 3 months",
                        "rel_type": "OVERRIDES_CLAUSE",
                    }
                ]
            )
        return _FakeResult()


class _FakeSession:
    def __init__(self, calls: list[tuple[str, dict]], doc_hashes: dict[str, str], docs: list[dict]) -> None:
        self._tx = _FakeTx(calls, doc_hashes, docs)

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, cypher: str, **params: object) -> _FakeResult:
        return self._tx.run(cypher, **params)

    def execute_read(self, fn):
        return fn(self._tx)

    def execute_write(self, fn):
        return fn(self._tx)


class _FakeDriver:
    def __init__(self, doc_hashes: dict[str, str] | None = None, docs: list[dict] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.doc_hashes = doc_hashes or {}
        self.docs = docs or []

    def session(self) -> _FakeSession:
        return _FakeSession(self.calls, self.doc_hashes, self.docs)


class _FakeClient:
    def __init__(self, doc_hashes: dict[str, str] | None = None, docs: list[dict] | None = None) -> None:
        self.driver = _FakeDriver(doc_hashes, docs)


def test_build_fulltext_query_sanitizes_punctuation() -> None:
    expr = build_fulltext_query("What about 444444444444 / Reg 25(1)(vii) & NOT broken?")
    assert "/" not in expr
    assert "(" not in expr
    assert "444444444444" in expr
    assert "reg" in expr


def test_repository_search_expands_overrides() -> None:
    repo = GraphRepository(_FakeClient())
    hits = repo.search("Empanelment ISO CMM", query_embedding=[0.1, 0.2])
    by_id = {h.doc_id: h for h in hits}
    assert by_id["06"].hop_source == "hybrid:rrf"
    assert by_id["11"].hop_source == "vector"
    assert by_id["08"].hop_source == "graph:OVERRIDES_CLAUSE"


def test_repository_batches_clauses_and_edges() -> None:
    client = _FakeClient()
    repo = GraphRepository(client)
    meta = DocumentMeta("06", "06.docx", "Empanelment", "NSE", "", "", "2025-07-22", "2025-07-22", "active")
    clauses = [
        ClauseNode("06:p1:c0", "06", 1, 0, "1", "clause a", "[]", 0, False, False),
        ClauseNode("06:p1:c1", "06", 1, 1, "2", "clause b", "[]", 0, False, False),
    ]
    repo.replace_document(meta, "abc123", 1, clauses)
    repo.sync_authority_edges(
        [meta],
        [AuthorityEdge("08", "06", "AMENDS_IN_PART", "iso", "2025-09-19", "note")],
    )
    repo.sync_clause_overrides(
        [ClauseOverride("08:p3:c0", "06:p1:c0", "OVERRIDES_CLAUSE", "iso", "2025-09-19", "note")]
    )
    queries_run = [q for q, _ in client.driver.calls]
    assert any("UNWIND $clauses" in q for q in queries_run)
    assert any("UNWIND $pairs" in q for q in queries_run)
    assert any("AMENDS_IN_PART" in q for q in queries_run)
    assert any("OVERRIDES_CLAUSE" in q for q in queries_run)


def test_pipeline_skips_unchanged_documents(tmp_path: pathlib.Path, monkeypatch) -> None:
    sample = tmp_path / "sample.docx"
    sample.write_bytes(b"dummy")
    digest = "deadbeef"
    monkeypatch.setattr("compliance_planner.graph.pipeline.file_sha256", lambda _: digest)

    existing_doc = {
        "doc_id": "sample",
        "filename": "sample.docx",
        "title": "Sample",
        "issuer": "NSE",
        "circular_no": "",
        "regulation_id": "",
        "issued_date": "2025-07-22",
        "effective_date": "2025-07-22",
        "status": "active",
    }
    repo = GraphRepository(_FakeClient(doc_hashes={"sample": digest}, docs=[existing_doc]))
    stats = IngestionPipeline(repo).run(tmp_path)
    assert stats.skipped_docs == 1
    assert stats.ingested_docs == 0
