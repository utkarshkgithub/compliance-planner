import hashlib
import json
import pathlib
import re

from compliance_planner.ingestion.metadata_extractor import find_circular_identifiers
from compliance_planner.models.corpus import ClauseNode, PageExtraction

_SECTION_RE = re.compile(
    r"^(?:"
    r"(?:Section|CHAPTER|Annexure|Reg(?:ulation)?\.?)\s+[A-Z0-9IVX]+(?:\.[0-9]+)*"
    r"|[A-Z]\.\d+(?:\.\d+)*\.?"
    r"|\d+(?:\.\d+){1,5}\.?"
    r"|Q\d+\b"
    r"|\([ivx]+\)"
    r"|\d+\."
    r")\b",
    re.IGNORECASE,
)


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def extract_circular_refs(
    text: str,
    self_doc_id: str,
    circular_index: dict[str, str],
) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key in find_circular_identifiers(text):
        target_doc = circular_index.get(key)
        if target_doc and target_doc != self_doc_id and (target_doc, key) not in seen:
            seen.add((target_doc, key))
            refs.append((target_doc, key))
    return refs


def _format_table_markdown(table: list[list[str]]) -> str:
    if not table:
        return ""
    header = " | ".join(table[0])
    sep = " | ".join("---" for _ in table[0])
    rows = [" | ".join(row) for row in table[1:]]
    return "\n".join([header, sep, *rows])


def segment_page_clauses(
    doc_id: str,
    page_ext: PageExtraction,
    max_chars: int = 1600,
) -> list[ClauseNode]:
    if page_ext.is_deleted:
        return [
            ClauseNode(
                clause_id=f"{doc_id}:p{page_ext.page}:c0",
                doc_id=doc_id,
                page=page_ext.page,
                seq=0,
                section_ref="",
                text="",
                tables_json="[]",
                ocr_patches=page_ext.ocr_patches,
                is_toc=page_ext.is_toc,
                is_deleted=True,
            )
        ]

    lines = [ln for ln in page_ext.text.splitlines() if ln.strip()]
    buckets: list[tuple[str, list[str]]] = []
    cur_ref = f"p{page_ext.page}"
    cur_lines: list[str] = []

    for ln in lines:
        match = _SECTION_RE.match(ln)
        cur_len = sum(len(x) + 1 for x in cur_lines)
        if match and cur_lines and (cur_len >= 220 or len(cur_lines) >= 3):
            buckets.append((cur_ref, cur_lines))
            cur_ref = match.group(0).rstrip(".")
            cur_lines = [ln]
        else:
            if match and not cur_lines:
                cur_ref = match.group(0).rstrip(".")
            if cur_len + len(ln) > max_chars and cur_lines:
                buckets.append((cur_ref, cur_lines))
                cur_lines = [ln]
            else:
                cur_lines.append(ln)

    if cur_lines:
        buckets.append((cur_ref, cur_lines))

    if not buckets:
        buckets.append((f"p{page_ext.page}", [page_ext.text.strip()]))

    tables_json = json.dumps(page_ext.tables, ensure_ascii=False)
    table_suffix = ""
    if page_ext.tables and not page_ext.is_toc:
        formatted = "\n\n".join(_format_table_markdown(t) for t in page_ext.tables)
        if formatted:
            table_suffix = f"\n\n[TABLES]\n{formatted}"

    nodes: list[ClauseNode] = []
    for idx, (sec_ref, chunk_lines) in enumerate(buckets):
        body = "\n".join(chunk_lines)
        if idx == len(buckets) - 1 and table_suffix:
            body = f"{body}{table_suffix}"
        nodes.append(
            ClauseNode(
                clause_id=f"{doc_id}:p{page_ext.page}:c{idx}",
                doc_id=doc_id,
                page=page_ext.page,
                seq=idx,
                section_ref=sec_ref,
                text=body,
                tables_json=tables_json if idx == len(buckets) - 1 else "[]",
                ocr_patches=page_ext.ocr_patches if idx == 0 else 0,
                is_toc=page_ext.is_toc,
                is_deleted=False,
            )
        )
    return nodes
