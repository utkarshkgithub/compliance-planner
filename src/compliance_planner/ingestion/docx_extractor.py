import pathlib
import re
import docx

from compliance_planner.ingestion.types import PageExtraction

_MULTI_SPACE_RE = re.compile(r" {2,}")
_PAGE_BREAK_TYPE_ATTR = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type"


def _is_page_break(node: object) -> bool:
    return node.tag.endswith("}lastRenderedPageBreak") or (
        node.tag.endswith("}br") and node.get(_PAGE_BREAK_TYPE_ATTR) == "page"
    )


def _paragraph_pieces(element: object) -> list[str | None]:
    """The paragraph's text split at page breaks; None marks a break."""
    pieces: list[str | None] = []
    text: list[str] = []
    for node in element.iter():
        if _is_page_break(node):
            pieces.append("".join(text))
            pieces.append(None)
            text = []
        elif node.tag.endswith("}t") and node.text:
            text.append(node.text)
        elif node.tag.endswith("}tab"):
            text.append("\t")
        elif node.tag.endswith("}br") or node.tag.endswith("}cr"):
            text.append("\n")
    pieces.append("".join(text))
    return pieces


def extract_docx_pages(path: pathlib.Path) -> list[PageExtraction]:
    doc = docx.Document(path)
    pages_lines: dict[int, list[str]] = {1: []}
    pages_tables: dict[int, list[list[list[str]]]] = {}
    current_page = 1

    para_map = {p._element: p for p in doc.paragraphs}
    table_map = {t._element: t for t in doc.tables}

    for child in doc.element.body:
        if child in para_map:
            for piece in _paragraph_pieces(child):
                if piece is None:
                    if pages_lines.get(current_page):
                        current_page += 1
                        pages_lines.setdefault(current_page, [])
                    continue
                text = _MULTI_SPACE_RE.sub(" ", piece).strip()
                if text:
                    pages_lines.setdefault(current_page, []).append(text)
        elif child in table_map:
            rows = [
                [_MULTI_SPACE_RE.sub(" ", cell.text).strip() for cell in row.cells]
                for row in table_map[child].rows
            ]
            rows = [r for r in rows if any(r)]
            if rows:
                pages_tables.setdefault(current_page, []).append(rows)
                for r in rows:
                    pages_lines.setdefault(current_page, []).append(" | ".join(r))

    return [
        PageExtraction(
            page=pno,
            text="\n".join(pages_lines[pno]),
            tables=pages_tables.get(pno, []),
            ocr_patches=0,
            is_toc=False,
            is_deleted=len(pages_lines[pno]) == 0,
        )
        for pno in sorted(pages_lines)
    ]
