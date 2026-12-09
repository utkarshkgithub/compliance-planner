from collections import defaultdict
from dataclasses import replace
import pathlib

from compliance_planner.graph.enricher import SemanticEdgeEnricher
from compliance_planner.graph.repository import GraphRepository
from compliance_planner.ingestion import (
    ClauseEmbedder,
    discover_documents,
    extract_circular_refs,
    extract_document_meta,
    extract_docx_pages,
    extract_pdf_pages,
    file_sha256,
    infer_authority_graph,
    segment_page_clauses,
)
from compliance_planner.models.corpus import ClauseNode, DocumentMeta, GraphStats, PageExtraction


class IngestionPipeline:
    def __init__(
        self,
        repository: GraphRepository,
        enricher: SemanticEdgeEnricher | None = None,
        embedder: ClauseEmbedder | None = None,
    ) -> None:
        self._repository = repository
        self._enricher = enricher
        self._embedder = embedder

    def _reconstruct_pages_from_graph(self, doc_id: str) -> list[PageExtraction]:
        rows = self._repository.get_doc_active_clauses(doc_id)
        by_page: dict[int, list[str]] = defaultdict(list)
        for row in rows:
            by_page[int(row["page"])].append(str(row["text"]))
        return [
            PageExtraction(
                page=pno,
                text="\n".join(by_page[pno]),
                tables=[],
                ocr_patches=0,
                is_toc=False,
                is_deleted=False,
            )
            for pno in sorted(by_page)
        ]

    def _embed_clauses(self, meta: DocumentMeta, clauses: list[ClauseNode]) -> list[ClauseNode]:
        if self._embedder is None:
            return clauses
        active_indices = [
            i for i, c in enumerate(clauses) if not c.is_deleted and not c.is_toc and c.text.strip()
        ]
        if not active_indices:
            return clauses
        passages = [
            f"{meta.title} | {clauses[i].section_ref}\n{clauses[i].text}"
            for i in active_indices
        ]
        vectors = self._embedder.embed_passages(passages)
        updated = list(clauses)
        for idx, vec in zip(active_indices, vectors):
            updated[idx] = replace(updated[idx], embedding=vec)
        return updated

    def run(
        self,
        docs_dir: str | pathlib.Path,
        force: bool = False,
        enrich: bool = False,
    ) -> GraphStats:
        paths = discover_documents(docs_dir)
        dims = self._embedder.dimensions if self._embedder is not None else 768
        self._repository.ensure_schema(embedding_dim=dims)

        active_doc_ids = [p.stem for p in paths]
        self._repository.prune_stale_documents(active_doc_ids)

        existing_hashes = self._repository.get_document_hashes()
        existing_metas = {m.doc_id: m for m in self._repository.get_all_documents()}

        all_metas: list[DocumentMeta] = []
        pages_by_doc: dict[str, list[PageExtraction]] = {}
        clauses_by_doc: dict[str, list[ClauseNode]] = {}
        ingested = 0
        skipped = 0

        for path in paths:
            doc_id = path.stem
            digest = file_sha256(path)
            if not force and existing_hashes.get(doc_id) == digest and doc_id in existing_metas:
                all_metas.append(existing_metas[doc_id])
                skipped += 1
                continue

            suffix = path.suffix.lower()
            if suffix == ".pdf":
                pages = extract_pdf_pages(path)
            elif suffix == ".docx":
                pages = extract_docx_pages(path)
            else:
                raise ValueError(f"Unsupported document format: {path.name}")

            meta = extract_document_meta(path, pages)
            clauses = [
                clause
                for page_ext in pages
                for clause in segment_page_clauses(doc_id, page_ext)
            ]
            clauses = self._embed_clauses(meta, clauses)
            self._repository.replace_document(
                meta=meta,
                sha256=digest,
                page_count=len(pages),
                clauses=clauses,
            )
            all_metas.append(meta)
            pages_by_doc[doc_id] = pages
            clauses_by_doc[doc_id] = clauses
            ingested += 1

        if ingested > 0 or force:
            for meta in all_metas:
                if meta.doc_id not in pages_by_doc:
                    pages_by_doc[meta.doc_id] = self._reconstruct_pages_from_graph(meta.doc_id)

            updated_metas, authority_edges, circular_index = infer_authority_graph(all_metas, pages_by_doc)
            self._repository.sync_authority_edges(updated_metas, authority_edges)

            refs_by_doc: dict[str, list[dict[str, str]]] = {}
            for doc_id, clauses in clauses_by_doc.items():
                doc_refs: list[dict[str, str]] = []
                for c in clauses:
                    if not c.is_deleted and not c.is_toc:
                        for target_doc, circular_no in extract_circular_refs(c.text, doc_id, circular_index):
                            doc_refs.append(
                                {
                                    "clause_id": c.clause_id,
                                    "target_doc": target_doc,
                                    "circular_no": circular_no,
                                }
                            )
                refs_by_doc[doc_id] = doc_refs
            if refs_by_doc:
                self._repository.sync_circular_refs(refs_by_doc)

        if enrich and self._enricher is not None:
            self._enricher.enrich()

        return self._repository.stats(ingested_docs=ingested, skipped_docs=skipped)
