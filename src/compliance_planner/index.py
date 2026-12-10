"""Chunk index on local disk: chunks.jsonl + embeddings.npy, hybrid BM25 + vector search."""

from dataclasses import asdict, dataclass
import hashlib
import json
import pathlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

from compliance_planner.ingestion import (
    ClauseEmbedder,
    extract_docx_pages,
    extract_pdf_pages,
    segment_page_clauses,
)
from compliance_planner.precedence import Manifest

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RRF_K = 60


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc stem>:p<page>:c<seq>"
    doc: str  # source filename, e.g. 05_NSE_...pdf
    page: int  # 1-based page in the source file
    section: str
    text: str


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def passage_text(chunk: Chunk, manifest: Manifest) -> str:
    """Text that gets embedded/BM25-indexed for a chunk: document title + section + body."""
    return f"{manifest.docs[chunk.doc].title} | {chunk.section}\n{chunk.text}"


def extract_chunks(docs_dir: pathlib.Path, manifest: Manifest) -> list[Chunk]:
    """Extract and segment every document in the manifest (CPU heavy: PDF parsing + OCR)."""
    chunks: list[Chunk] = []
    for file in sorted(manifest.docs):
        path = docs_dir / file
        pages = extract_pdf_pages(path) if path.suffix.lower() == ".pdf" else extract_docx_pages(path)
        for page in pages:
            for c in segment_page_clauses(path.stem, page):
                if c.is_deleted or c.is_toc or not c.text.strip():
                    continue
                chunks.append(Chunk(id=c.clause_id, doc=file, page=c.page, section=c.section_ref, text=c.text))
    return chunks


def write_index(out_dir: pathlib.Path, chunks: list[Chunk], vectors: np.ndarray, embedding_model: str) -> None:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape[0] != len(chunks):
        raise ValueError(f"{len(chunks)} chunks but {vectors.shape[0]} vectors")
    if len(chunks):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    np.save(out_dir / "embeddings.npy", vectors)
    (out_dir / "meta.json").write_text(json.dumps({"embedding_model": embedding_model, "chunks": len(chunks)}))


def build_index(
    docs_dir: pathlib.Path,
    out_dir: pathlib.Path,
    manifest: Manifest,
    embedder: ClauseEmbedder,
) -> list[Chunk]:
    """Extract, embed and write the index in one go."""
    chunks = extract_chunks(docs_dir, manifest)
    vectors = embedder.embed_passages([passage_text(c, manifest) for c in chunks])
    write_index(out_dir, chunks, np.asarray(vectors), embedder.model_name)
    return chunks


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: ClauseEmbedder, manifest: Manifest) -> None:
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        # Identifies the index contents, so cached answers never outlive a re-ingest.
        digest = hashlib.sha256()
        for c in chunks:
            digest.update(f"{c.id}\x00{c.text}\x00".encode())
        self.fingerprint = digest.hexdigest()[:16]
        self._vectors = vectors
        self._embedder = embedder
        self._bm25 = BM25Okapi([_tokenize(passage_text(c, manifest)) for c in chunks])
        doc_rows: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            doc_rows.setdefault(c.doc, []).append(i)
        self._doc_rows = {d: np.asarray(rows) for d, rows in doc_rows.items()}

    @classmethod
    def load(cls, index_dir: pathlib.Path, embedder: ClauseEmbedder, manifest: Manifest) -> "Index":
        meta = json.loads((index_dir / "meta.json").read_text())
        if meta["embedding_model"] != embedder.model_name:
            raise ValueError(
                f"index built with {meta['embedding_model']} but embedder is {embedder.model_name}; re-run ingest"
            )
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        vectors = np.load(index_dir / "embeddings.npy")
        return cls(chunks, vectors, embedder, manifest)

    def embed_query(self, query: str) -> np.ndarray:
        v = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v

    def search(self, query: str, allowed_docs: set[str], k: int = 8, pool: int = 50) -> list[Chunk]:
        """Hybrid search restricted to allowed_docs; BM25 and vector rankings fused with RRF."""
        mask = np.array([c.doc in allowed_docs for c in self.chunks])
        bm25 = np.where(mask, self._bm25.get_scores(_tokenize(query)), -np.inf)
        cos = np.where(mask, self._vectors @ self.embed_query(query), -np.inf)

        fused: dict[int, float] = {}
        for scores in (bm25, cos):
            for rank, i in enumerate(np.argsort(-scores)[:pool]):
                if np.isfinite(scores[i]):
                    fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (_RRF_K + rank + 1)
        top = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
        return [self.chunks[i] for i in top]

    def nearest_in_doc(self, doc: str, query_vec: np.ndarray, k: int = 2) -> list[Chunk]:
        rows = self._doc_rows.get(doc)
        if rows is None:
            return []
        sims = self._vectors[rows] @ query_vec
        return [self.chunks[int(rows[i])] for i in np.argsort(-sims)[:k]]
