from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    filename: str
    title: str
    issuer: str
    circular_no: str
    regulation_id: str
    issued_date: str
    effective_date: str
    status: str


@dataclass(frozen=True)
class AuthorityEdge:
    src_doc: str
    dst_doc: str
    edge_type: str
    scope: str
    effective_date: str
    note: str


@dataclass(frozen=True)
class ClauseOverride:
    src_clause_id: str
    dst_clause_id: str
    edge_type: str
    scope: str
    effective_date: str
    note: str


@dataclass(frozen=True)
class PageExtraction:
    page: int
    text: str
    tables: list[list[list[str]]]
    ocr_patches: int
    is_toc: bool
    is_deleted: bool


@dataclass(frozen=True)
class ClauseNode:
    clause_id: str
    doc_id: str
    page: int
    seq: int
    section_ref: str
    text: str
    tables_json: str
    ocr_patches: int
    is_toc: bool
    is_deleted: bool
    embedding: list[float] | None = None


@dataclass(frozen=True)
class SearchHit:
    clause_id: str
    doc_id: str
    filename: str
    status: str
    page: int
    section_ref: str
    text: str
    score: float
    hop_source: str


@dataclass(frozen=True)
class GraphStats:
    documents: int
    active_clauses: int
    deleted_pages: int
    toc_clauses: int
    ocr_patches: int
    relationships: int
    ingested_docs: int = 0
    skipped_docs: int = 0
