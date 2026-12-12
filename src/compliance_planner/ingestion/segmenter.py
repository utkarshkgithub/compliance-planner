import json
import re

from compliance_planner.ingestion.types import ClauseNode, PageExtraction

# A line that opens a clause. Every alternative ends at whitespace or the end of the line, not at a
# word boundary: "1. Text" has no word boundary between the full stop and the space, so a pattern
# ending in \b never matched plain numbered clauses and whole pages stayed in one passage.
_SECTION_RE = re.compile(
    r"^(?:"
    r"(?:Section|CHAPTER|Annexure|Reg(?:ulation)?\.?)\s+[A-Z0-9IVX]+(?:\.[0-9]+)*\b"
    r"|[A-Z]\.\d+(?:\.\d+)*\.?(?=\s|$)"  # A.1.2
    r"|\d+(?:\.\d+){1,5}\.?(?=\s|$)"  # 8.1.12.
    r"|Q\d+\b"
    r"|\((?:[ivx]{1,5}|[a-z]{1,2}|\d{1,2})\)(?=\s)"  # (iv) (a) (2)
    r"|(?:\d{1,2}|[a-z]|[ivx]{1,5})[.)](?=\s)"  # 1. A. a. ii. IV. a) 1)
    r")",
    re.IGNORECASE,
)
_SENTENCE_END = (".", ";", ":")
# A clause shorter than this stays with the one that follows it. 500 was measured best: shorter
# passages carried less text per slot and reached fewer of the facts an answer needs.
MIN_CLAUSE_CHARS = 500


def starts_clause(line: str) -> bool:
    """Whether a line opens a numbered or lettered clause."""
    return bool(_SECTION_RE.match(line.strip()))


def _format_table_markdown(table: list[list[str]], max_chars: int = 1600) -> list[str]:
    """Format one table as markdown chunk(s), repeating the header when an oversized table is split."""
    if not table:
        return []
    header = " | ".join(table[0])
    sep = " | ".join("---" for _ in table[0])
    rows = [" | ".join(row) for row in table[1:]]
    if not rows:
        return [f"{header}\n{sep}"]
    chunks: list[str] = []
    prefix = f"{header}\n{sep}"
    cur_rows: list[str] = []
    cur_len = len(prefix)
    for row in rows:
        if cur_rows and cur_len + 1 + len(row) > max_chars:
            chunks.append("\n".join([prefix, *cur_rows]))
            cur_rows = [row]
            cur_len = len(prefix) + 1 + len(row)
        else:
            cur_rows.append(row)
            cur_len += 1 + len(row)
    if cur_rows:
        chunks.append("\n".join([prefix, *cur_rows]))
    return chunks


def segment_page_clauses(
    doc_id: str,
    page_ext: PageExtraction,
    max_chars: int = 1600,
    min_chars: int = MIN_CLAUSE_CHARS,
    min_lines: int = 0,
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
        if match and cur_lines and (cur_len >= min_chars or (min_lines and len(cur_lines) >= min_lines)):
            buckets.append((cur_ref, cur_lines))
            cur_ref = match.group(0).rstrip(".")
            cur_lines = [ln]
        else:
            if match and not cur_lines:
                cur_ref = match.group(0).rstrip(".")
            if cur_len + len(ln) > max_chars and cur_lines:
                # Too long for one passage: cut after the last line that ends a sentence, so the
                # passage does not stop in the middle of one (falling back to the line break).
                cut = len(cur_lines)
                for j in range(len(cur_lines) - 1, len(cur_lines) // 2 - 1, -1):
                    if cur_lines[j].rstrip().endswith(_SENTENCE_END):
                        cut = j + 1
                        break
                buckets.append((cur_ref, cur_lines[:cut]))
                cur_lines = [*cur_lines[cut:], ln]
            else:
                cur_lines.append(ln)

    if cur_lines:
        buckets.append((cur_ref, cur_lines))

    if not buckets:
        buckets.append((f"p{page_ext.page}", [page_ext.text.strip()]))

    tables_json = json.dumps(page_ext.tables, ensure_ascii=False)
    table_blocks: list[str] = []
    if page_ext.tables and not page_ext.is_toc:
        for t in page_ext.tables:
            table_blocks.extend(_format_table_markdown(t, max_chars=max_chars))

    nodes: list[ClauseNode] = []
    for idx, (sec_ref, chunk_lines) in enumerate(buckets):
        body = "\n".join(chunk_lines)
        attach_inline = (
            idx == len(buckets) - 1
            and len(table_blocks) == 1
            and len(body) + len(f"\n\n[TABLES]\n{table_blocks[0]}") <= max_chars
        )
        if attach_inline:
            body = f"{body}\n\n[TABLES]\n{table_blocks[0]}"
        nodes.append(
            ClauseNode(
                clause_id=f"{doc_id}:p{page_ext.page}:c{idx}",
                doc_id=doc_id,
                page=page_ext.page,
                seq=idx,
                section_ref=sec_ref,
                text=body,
                tables_json=tables_json if attach_inline else "[]",
                ocr_patches=page_ext.ocr_patches if idx == 0 else 0,
                is_toc=page_ext.is_toc,
                is_deleted=False,
            )
        )
    if table_blocks and not (len(table_blocks) == 1 and nodes and "[TABLES]" in nodes[-1].text):
        last_ref = buckets[-1][0]
        for t_idx, block in enumerate(table_blocks):
            seq = len(nodes)
            nodes.append(
                ClauseNode(
                    clause_id=f"{doc_id}:p{page_ext.page}:c{seq}",
                    doc_id=doc_id,
                    page=page_ext.page,
                    seq=seq,
                    section_ref=last_ref,
                    text=f"[TABLES]\n{block}",
                    tables_json=tables_json if t_idx == 0 else "[]",
                    ocr_patches=0,
                    is_toc=page_ext.is_toc,
                    is_deleted=False,
                )
            )
    return nodes
