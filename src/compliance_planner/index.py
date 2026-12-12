"""Chunk index on local disk: chunks.jsonl + embeddings.npy, hybrid BM25 + vector search."""

from dataclasses import asdict, dataclass
import collections
import dataclasses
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
from compliance_planner.ingestion.segmenter import starts_clause
from compliance_planner.precedence import Manifest

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# A section title: lettered, Roman-numeral, CHAPTER/PART, "Section N:", or numbered section title.
_HEADING_RE = re.compile(
    r"^(?:[A-H]\.|[IVX]{1,4}\.|CHAPTER\s+[IVXLC0-9]+|PART\s+[A-Z0-9IVX]+|Section\s+\d+(?:\.\d+)*[:\-–]?)\s+\S"
)
_NUM_HEADING_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\.\s+([A-Z]\S.*)$")
_NUM_ONLY_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\.$")
_NON_TITLE_RE = re.compile(
    r"\b(?:shall|must|will|may|is|are|was|were|has|have|had|can|could|should|would|does|do|did|"
    r"wishes|desirous|receives|exceeding|requires|required|mandated)\b",
    re.IGNORECASE,
)
_RRF_K = 60


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc stem>:p<page>:c<seq>"
    doc: str  # source filename, e.g. 05_NSE_...pdf
    page: int  # 1-based page in the source file
    section: str
    text: str
    # A clause that runs over a page break is one passage: (index in text, page) where each later
    # page begins. Empty for a passage on one page.
    page_starts: tuple[tuple[int, int], ...] = ()
    # Title of the section the passage belongs to; used for search only, never shown or quoted.
    heading: str = ""
    # Opening words of the parent clauses of a deep-numbered clause (e.g. for 7.3.2.1.2.1: the
    # titles of 7.3, 7.3.2, 7.3.2.1, 7.3.2.1.2); used for search only, never shown or quoted.
    path: str = ""

    @property
    def pages(self) -> list[int]:
        return [self.page, *(p for _, p in self.page_starts)]

    def page_at(self, index: int) -> int:
        """Page of the character at `index` in text: where a quote starting there is printed."""
        page = self.page
        for start, p in self.page_starts:
            if index >= start:
                page = p
        return page


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def passage_text(chunk: Chunk, manifest: Manifest) -> str:
    """Text that gets embedded/BM25-indexed for a chunk: document title + section title + clause + body."""
    heading = f"{chunk.heading} | " if chunk.heading else ""
    path = f"{chunk.path} | " if chunk.path else ""
    return f"{manifest.docs[chunk.doc].title} | {heading}{path}{chunk.section}\n{chunk.text}"


_CLAUSE_NUM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.(?:\s+(.*))?$")
PATH_TITLE_CHARS = 90


def _with_paths(chunks: list[Chunk]) -> list[Chunk]:
    """Give each passage of a multi-level numbered clause the opening words of its parent clauses.

    A passage that starts at clause 7.3.2.1.2.1 ("Registration certificate as a Research Analyst")
    does not itself say it belongs to "7.3.2.1 Type of Algo ... Whitebox or Blackbox"; search could
    not connect it to a question about black-box algos. Clause openings are read in document
    order and the latest opening of a number is taken, so "5." in a later list replaces an earlier one.
    """
    out: list[Chunk] = []
    titles: dict[tuple[str, str], str] = {}
    for c in chunks:
        lines = [ln.strip() for ln in c.text.split("[TABLES]")[0].splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            m = _CLAUSE_NUM_RE.match(line)
            if m is None:
                continue
            rest = m.group(2) or (lines[i + 1] if i + 1 < len(lines) and not _CLAUSE_NUM_RE.match(lines[i + 1]) else "")
            if rest:
                titles[(c.doc, m.group(1))] = rest[:PATH_TITLE_CHARS]  # the latest one is the parent
        first = _CLAUSE_NUM_RE.match(lines[0]) if lines else None
        if first is None or "." not in first.group(1):
            out.append(c)
            continue
        parts = first.group(1).split(".")
        parents = [".".join(parts[:n]) for n in range(1, len(parts))]
        path = " > ".join(f"{p} {titles[(c.doc, p)]}" for p in parents if (c.doc, p) in titles)
        out.append(dataclasses.replace(c, path=path) if path else c)
    return out


def _headings(lines: list[str]) -> list[str | None]:
    """For each line, the section title it starts, if it is one."""
    out: list[str | None] = []
    for i, line in enumerate(lines):
        s = line.strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if (
            _HEADING_RE.match(s) is not None
            and len(s) < 100
            and not s.endswith((".", ";", ","))
            and not nxt[:1].islower()  # a wrapped sentence continues in lower case
        ):
            out.append(s.rstrip(":–- "))
        elif _NUM_ONLY_RE.match(s) and nxt and nxt[0].isupper():
            # PDFs like 05_NSE often put "4." on its own line before "Chronology to be followed..."
            title_part = re.split(r"\s[-–]\s+(?:As per|For )", nxt)[0].strip()
            if (
                len(title_part) < 95
                and not title_part.endswith((".", ";", ","))
                and not _NON_TITLE_RE.search(title_part)
            ):
                out.append(f"{s} {title_part}".rstrip(":–- "))
            else:
                out.append(None)
        elif (
            (m := _NUM_HEADING_RE.match(s)) is not None
            and len(s) < 95
            and not s.endswith((".", ";", ","))
            and not nxt[:1].islower()
            and (s.endswith(":") or not _NON_TITLE_RE.search(m.group(2)))
        ):
            out.append(s.rstrip(":–- "))
        else:
            out.append(None)
    return out


def _with_headings(chunks: list[Chunk]) -> list[Chunk]:
    """Give each passage the section title in force where it starts (titles carry across pages)."""
    out: list[Chunk] = []
    current = ""
    for c in chunks:
        lines = [ln for ln in c.text.split("[TABLES]")[0].splitlines() if ln.strip()]
        titles = _headings(lines)
        start = titles[0] if titles and titles[0] else current
        out.append(dataclasses.replace(c, heading=start))
        for title in titles:
            if title:
                current = title
    return out


_SENTENCE_END = (".", ";", ":", "?")


def _running_header(pages_lines: list[list[str]]) -> str | None:
    """A first line printed on most pages of a document (e.g. the issuer's name), if any."""
    firsts = collections.Counter(lines[0].strip() for lines in pages_lines if lines)
    if not firsts:
        return None
    line, n = firsts.most_common(1)[0]
    return line if n >= 3 and n >= len(pages_lines) / 2 else None


def _join_page_breaks(chunks: list[Chunk], header: str | None) -> list[Chunk]:
    """Join a clause cut by a page break into one passage that keeps both page numbers.

    The last passage of a page continues on the next page when it does not end a sentence and
    the next page's first line (after a running header) does not start a new clause.
    """
    out: list[Chunk] = []
    for c in chunks:
        prev = out[-1] if out else None
        if prev is not None and prev.doc == c.doc and c.page == prev.pages[-1] + 1 and c.id.endswith(":c0"):
            lines = [ln for ln in c.text.splitlines() if ln.strip()]
            if lines and header and lines[0].strip() == header:
                lines = lines[1:]
            tail = prev.text.split("[TABLES]")[0].rstrip()
            if lines and "[TABLES]" not in prev.text and not tail.endswith(_SENTENCE_END) and not starts_clause(lines[0]):
                body = "\n".join(lines)
                start = len(prev.text) + 1
                out[-1] = dataclasses.replace(prev, text=f"{prev.text}\n{body}", page_starts=(*prev.page_starts, (start, c.page)))
                continue
        out.append(c)
    return out


def extract_chunks(docs_dir: pathlib.Path, manifest: Manifest) -> list[Chunk]:
    """Extract and segment every document in the manifest (CPU heavy: PDF parsing + OCR)."""
    chunks: list[Chunk] = []
    for file in sorted(manifest.docs):
        path = docs_dir / file
        pages = extract_pdf_pages(path) if path.suffix.lower() == ".pdf" else extract_docx_pages(path)
        header = _running_header([[ln for ln in p.text.splitlines() if ln.strip()] for p in pages])
        doc_chunks: list[Chunk] = []
        for page in pages:
            for c in segment_page_clauses(path.stem, page):
                if c.is_deleted or c.is_toc or not c.text.strip():
                    continue
                doc_chunks.append(Chunk(id=c.clause_id, doc=file, page=c.page, section=c.section_ref, text=c.text))
        chunks.extend(_with_paths(_with_headings(_join_page_breaks(doc_chunks, header))))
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
    chunks = extract_chunks(docs_dir, manifest)
    vectors = embedder.embed_passages([passage_text(c, manifest) for c in chunks])
    write_index(out_dir, chunks, np.asarray(vectors), embedder.model_name)
    return chunks


def _chunk_from_json(row: dict) -> Chunk:
    row["page_starts"] = tuple(tuple(x) for x in row.get("page_starts", ()))
    return Chunk(**row)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: ClauseEmbedder, manifest: Manifest) -> None:
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        # Identifies the index contents, so cached answers never outlive a re-ingest.
        digest = hashlib.sha256()
        for c in chunks:
            digest.update(f"{c.id}\x00{c.text}\x00{c.page_starts}\x00{c.heading}\x00{c.path}\x00".encode())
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
            chunks = [_chunk_from_json(json.loads(line)) for line in f]
        vectors = np.load(index_dir / "embeddings.npy")
        return cls(chunks, vectors, embedder, manifest)

    def embed_query(self, query: str) -> np.ndarray:
        v = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v

    def catalog(self, manifest: Manifest) -> str:
        """Compact summary of in-force documents and major sections for query generation."""
        sections_by_doc: dict[str, list[str]] = collections.defaultdict(list)
        seen: dict[str, set[str]] = collections.defaultdict(set)

        def add_heading(doc: str, raw: str) -> None:
            h = raw.strip()
            if not h or len(h) > 85:
                return
            if re.search(r"(?:circular\s+no\.|dated\s+\w+\s+\d+|check$)", h, re.I):
                return
            if re.search(r"\b(?:by|of|who|to|and|the|for|in|with|from|as|a|an|shall|must|may|will|is|are)$", h, re.I):
                return
            is_major = bool(
                re.match(r"^(?:Section\s+\d+:|CHAPTER\s+[IVX]+|[A-H]\.\s+[A-Z]|[IVX]{1,4}\.\s+[A-Z])", h)
                or (re.match(r"^\d{1,2}\.\s+[A-Z]", h) and not re.match(r"^\d+\.\d+", h))
            )
            if not is_major:
                return
            short = re.split(r"\s[-–]\s", h)[0].rstrip(":–- ")[:48].strip()
            if short and short not in seen[doc]:
                seen[doc].add(short)
                sections_by_doc[doc].append(short)

        for c in self.chunks:
            if not manifest.in_force(c.doc):
                continue
            if c.heading:
                add_heading(c.doc, c.heading)
            for ln in c.text.split("[TABLES]")[0].splitlines():
                add_heading(c.doc, ln)

        lines = []
        for f in sorted(manifest.docs):
            if not manifest.in_force(f):
                continue
            d = manifest.docs[f]
            picked = sections_by_doc[f][:8]
            sec = f" ({'; '.join(picked)})" if picked else ""
            lines.append(f"- {d.issuer} {d.date}: {d.title[:58]}{sec}")
        return "\n".join(lines)

    def search(self, query: str, allowed_docs: set[str], k: int = 8, pool: int = 200) -> list[Chunk]:
        """Hybrid search restricted to allowed_docs; normalized BM25 and cosine similarity fused."""
        mask = np.array([c.doc in allowed_docs for c in self.chunks])
        if not mask.any():
            return []
        bm25 = np.where(mask, self._bm25.get_scores(_tokenize(query)), -np.inf)
        cos = np.where(mask, self._vectors @ self.embed_query(query), -np.inf)

        b_top = np.argsort(-bm25)[:pool]
        c_top = np.argsort(-cos)[:pool]
        b_max = max(float(bm25[b_top[0]]), 1e-6) if np.isfinite(bm25[b_top[0]]) else 1.0
        c_valid = [int(i) for i in c_top if np.isfinite(cos[i])]
        c_min = float(cos[c_valid[-1]]) if c_valid else 0.0
        c_rng = max((float(cos[c_valid[0]]) - c_min) if c_valid else 1.0, 1e-6)

        fused: dict[int, float] = {}
        for i in b_top:
            if np.isfinite(bm25[i]) and bm25[i] > 0:
                fused[int(i)] = fused.get(int(i), 0.0) + 0.45 * (float(bm25[i]) / b_max)
        for i in c_valid:
            fused[i] = fused.get(i, 0.0) + 0.55 * ((float(cos[i]) - c_min) / c_rng)
        top = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
        return [self.chunks[i] for i in top]

    def nearest_in_doc(self, doc: str, query_vec: np.ndarray, k: int = 2) -> list[Chunk]:
        rows = self._doc_rows.get(doc)
        if rows is None:
            return []
        sims = self._vectors[rows] @ query_vec
        return [self.chunks[int(rows[i])] for i in np.argsort(-sims)[:k]]
