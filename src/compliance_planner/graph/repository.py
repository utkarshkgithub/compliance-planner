from collections import defaultdict
import re

from compliance_planner.graph import queries
from compliance_planner.graph.client import Neo4jClient
from compliance_planner.ingestion.embeddings import ClauseEmbedder
from compliance_planner.models.corpus import (
    AuthorityEdge,
    ClauseNode,
    ClauseOverride,
    DocumentMeta,
    GraphStats,
    SearchHit,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_RRF_K = 60.0


def build_fulltext_query(query: str) -> str:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(query):
        low = raw.lower()
        if len(low) >= 2 and low not in {"and", "or", "not"} and low not in tokens:
            tokens.append(low)
    return " OR ".join(tokens[:18])


class GraphRepository:
    def __init__(self, client: Neo4jClient, embedder: ClauseEmbedder | None = None) -> None:
        self._client = client
        self._embedder = embedder

    def ensure_schema(self, embedding_dim: int = 768) -> None:
        with self._client.driver.session() as session:
            for cypher in queries.SCHEMA_QUERIES:
                session.run(cypher).consume()
            session.run(queries.vector_index_query(embedding_dim)).consume()
            session.run(queries.AWAIT_INDEXES).consume()

    def get_document_hashes(self) -> dict[str, str]:
        with self._client.driver.session() as session:
            rows = session.execute_read(lambda tx: list(tx.run(queries.GET_DOC_HASHES)))
            return {r["doc_id"]: r["sha256"] for r in rows}

    def get_all_documents(self) -> list[DocumentMeta]:
        with self._client.driver.session() as session:
            rows = session.execute_read(lambda tx: list(tx.run(queries.GET_ALL_DOCUMENTS)))
            return [
                DocumentMeta(
                    doc_id=r["doc_id"],
                    filename=r["filename"],
                    title=r["title"] or "",
                    issuer=r["issuer"] or "",
                    circular_no=r["circular_no"] or "",
                    regulation_id=r["regulation_id"] or "",
                    issued_date=r["issued_date"] or "",
                    effective_date=r["effective_date"] or "",
                    status=r["status"] or "active",
                )
                for r in rows
            ]

    def prune_stale_documents(self, active_doc_ids: list[str]) -> None:
        with self._client.driver.session() as session:
            session.execute_write(
                lambda tx: tx.run(queries.DELETE_STALE_DOCUMENTS, active_doc_ids=active_doc_ids)
            )

    def replace_document(
        self,
        meta: DocumentMeta,
        sha256: str,
        page_count: int,
        clauses: list[ClauseNode],
    ) -> None:
        clause_dicts = [
            {
                "clause_id": c.clause_id,
                "doc_id": c.doc_id,
                "page": c.page,
                "seq": c.seq,
                "section_ref": c.section_ref,
                "text": c.text,
                "tables_json": c.tables_json,
                "ocr_patches": c.ocr_patches,
                "is_toc": c.is_toc,
                "is_deleted": c.is_deleted,
                "embedding": c.embedding,
            }
            for c in clauses
        ]
        active = [c for c in clauses if not c.is_deleted and not c.is_toc]
        next_pairs = [
            {"src_id": active[i].clause_id, "dst_id": active[i + 1].clause_id}
            for i in range(len(active) - 1)
        ]

        def _write(tx: object) -> None:
            tx.run(queries.DELETE_DOCUMENT_CLAUSES, doc_id=meta.doc_id)
            tx.run(
                queries.UPSERT_DOCUMENT,
                doc_id=meta.doc_id,
                filename=meta.filename,
                title=meta.title,
                sha256=sha256,
                issuer=meta.issuer,
                circular_no=meta.circular_no,
                regulation_id=meta.regulation_id,
                issued_date=meta.issued_date,
                effective_date=meta.effective_date,
                status=meta.status,
                page_count=page_count,
            )
            if clause_dicts:
                tx.run(queries.UPSERT_CLAUSES, doc_id=meta.doc_id, clauses=clause_dicts)
            if next_pairs:
                tx.run(queries.CREATE_NEXT_CLAUSES, pairs=next_pairs)

        with self._client.driver.session() as session:
            session.execute_write(_write)

    def sync_circular_refs(self, refs_by_doc: dict[str, list[dict[str, str]]]) -> None:
        def _write(tx: object) -> None:
            for doc_id, refs in refs_by_doc.items():
                tx.run(queries.CLEAR_CITES_CIRCULAR, doc_id=doc_id)
                if refs:
                    tx.run(queries.CREATE_CITES_CIRCULAR, refs=refs)

        with self._client.driver.session() as session:
            session.execute_write(_write)

    def sync_authority_edges(
        self,
        metas: list[DocumentMeta],
        authority_edges: list[AuthorityEdge],
    ) -> None:
        doc_grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for edge in authority_edges:
            doc_grouped[edge.edge_type].append(
                {
                    "src_doc": edge.src_doc,
                    "dst_doc": edge.dst_doc,
                    "scope": edge.scope,
                    "effective_date": edge.effective_date,
                    "note": edge.note,
                }
            )
        status_updates = [{"doc_id": m.doc_id, "status": m.status} for m in metas]

        def _write(tx: object) -> None:
            tx.run(queries.UPDATE_DOC_STATUS, updates=status_updates)
            tx.run(queries.CLEAR_AUTHORITY_EDGES)
            for edge_type, rows in doc_grouped.items():
                if edge_type in queries.DOC_EDGE_QUERIES:
                    tx.run(queries.DOC_EDGE_QUERIES[edge_type], rows=rows)

        with self._client.driver.session() as session:
            session.execute_write(_write)

    def sync_clause_overrides(self, overrides: list[ClauseOverride]) -> None:
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for ov in overrides:
            grouped[ov.edge_type].append(
                {
                    "src_clause_id": ov.src_clause_id,
                    "dst_clause_id": ov.dst_clause_id,
                    "scope": ov.scope,
                    "effective_date": ov.effective_date,
                    "note": ov.note,
                }
            )

        def _write(tx: object) -> None:
            tx.run(queries.CLEAR_OVERRIDE_EDGES)
            for edge_type, rows in grouped.items():
                if edge_type in queries.CLAUSE_OVERRIDE_QUERIES:
                    tx.run(queries.CLAUSE_OVERRIDE_QUERIES[edge_type], rows=rows)

        with self._client.driver.session() as session:
            session.execute_write(_write)

    def get_amending_doc_pairs(self) -> list[dict[str, str]]:
        with self._client.driver.session() as session:
            rows = session.execute_read(lambda tx: list(tx.run(queries.GET_AMENDING_DOC_PAIRS)))
            return [dict(r) for r in rows]

    def get_doc_active_clauses(self, doc_id: str) -> list[dict]:
        with self._client.driver.session() as session:
            rows = session.execute_read(
                lambda tx: list(tx.run(queries.GET_DOC_ACTIVE_CLAUSES, doc_id=doc_id))
            )
            return [dict(r) for r in rows]

    def search_in_doc(self, doc_id: str, query: str, limit: int = 3) -> list[dict]:
        ft_query = build_fulltext_query(query)
        if not ft_query:
            return []
        with self._client.driver.session() as session:
            rows = session.execute_read(
                lambda tx: list(
                    tx.run(queries.SEARCH_IN_DOC, doc_id=doc_id, search_query=ft_query, limit=limit)
                )
            )
            return [dict(r) for r in rows]

    def vector_search_in_doc(self, doc_id: str, embedding: list[float], limit: int = 3) -> list[dict]:
        with self._client.driver.session() as session:
            rows = session.execute_read(
                lambda tx: list(
                    tx.run(
                        queries.VECTOR_SEARCH_IN_DOC,
                        doc_id=doc_id,
                        embedding=embedding,
                        limit=limit,
                    )
                )
            )
            return [dict(r) for r in rows]

    def search(
        self,
        query: str,
        limit: int = 10,
        include_superseded: bool = False,
        include_toc: bool = False,
        query_embedding: list[float] | None = None,
    ) -> list[SearchHit]:
        ft_query = build_fulltext_query(query)
        if query_embedding is None and self._embedder is not None and query.strip():
            query_embedding = self._embedder.embed_query(query)
        if not ft_query and query_embedding is None:
            return []

        def _read(tx: object) -> list[SearchHit]:
            rrf_scores: dict[str, float] = defaultdict(float)
            sources_by_id: dict[str, set[str]] = defaultdict(set)
            records_by_id: dict[str, dict] = {}

            if ft_query:
                bm25_rows = list(
                    tx.run(
                        queries.FULLTEXT_SEARCH,
                        search_query=ft_query,
                        limit=max(limit * 2, 20),
                        include_superseded=include_superseded,
                        include_toc=include_toc,
                    )
                )
                for rank, r in enumerate(bm25_rows, start=1):
                    cid = r["clause_id"]
                    rrf_scores[cid] += 1.0 / (_RRF_K + rank)
                    sources_by_id[cid].add("fulltext")
                    records_by_id[cid] = dict(r)

            if query_embedding is not None:
                vec_rows = list(
                    tx.run(
                        queries.VECTOR_SEARCH,
                        top_k=max(limit * 3, 30),
                        embedding=query_embedding,
                        limit=max(limit * 2, 20),
                        include_superseded=include_superseded,
                        include_toc=include_toc,
                    )
                )
                for rank, r in enumerate(vec_rows, start=1):
                    cid = r["clause_id"]
                    rrf_scores[cid] += 1.0 / (_RRF_K + rank)
                    sources_by_id[cid].add("vector")
                    records_by_id.setdefault(cid, dict(r))

            ranked_ids = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:limit]
            hits: dict[str, SearchHit] = {}
            for cid in ranked_ids:
                r = records_by_id[cid]
                srcs = sources_by_id[cid]
                hop = "hybrid:rrf" if srcs == {"fulltext", "vector"} else next(iter(srcs))
                hits[cid] = SearchHit(
                    clause_id=cid,
                    doc_id=r["doc_id"],
                    filename=r["filename"],
                    status=r["status"],
                    page=int(r["page"]),
                    section_ref=r["section_ref"],
                    text=r["text"],
                    score=rrf_scores[cid],
                    hop_source=hop,
                )

            if hits:
                top_score = max(h.score for h in hits.values())
                expanded = list(tx.run(queries.EXPAND_OVERRIDES, seed_ids=list(hits.keys())))
                for r in expanded:
                    cid = r["clause_id"]
                    if cid not in hits:
                        hits[cid] = SearchHit(
                            clause_id=cid,
                            doc_id=r["doc_id"],
                            filename=r["filename"],
                            status=r["status"],
                            page=int(r["page"]),
                            section_ref=r["section_ref"],
                            text=r["text"],
                            score=top_score * 0.95,
                            hop_source=f"graph:{r['rel_type']}",
                        )
            return sorted(hits.values(), key=lambda x: x.score, reverse=True)[: limit + 4]

        with self._client.driver.session() as session:
            return session.execute_read(_read)

    def authority_lineage(self, doc_id: str) -> list[dict[str, str]]:
        with self._client.driver.session() as session:
            rows = session.execute_read(
                lambda tx: list(tx.run(queries.AUTHORITY_LINEAGE, doc_id=doc_id))
            )
            return [dict(r) for r in rows]

    def stats(self, ingested_docs: int = 0, skipped_docs: int = 0) -> GraphStats:
        with self._client.driver.session() as session:
            row = session.execute_read(lambda tx: tx.run(queries.STATS_QUERY).single())
            return GraphStats(
                documents=int(row["documents"]),
                active_clauses=int(row["active_clauses"]),
                deleted_pages=int(row["deleted_pages"]),
                toc_clauses=int(row["toc_clauses"]),
                ocr_patches=int(row["ocr_patches"]),
                relationships=int(row["relationships"]),
                ingested_docs=ingested_docs,
                skipped_docs=skipped_docs,
            )
