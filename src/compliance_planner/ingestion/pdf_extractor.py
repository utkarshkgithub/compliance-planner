from collections import Counter
import pathlib
import re

import pymupdf

from compliance_planner.ingestion.ocr import extract_low_text_page_ocr, extract_patch_ocr_items
from compliance_planner.ingestion.redlines import is_char_struck, strikethrough_rects
from compliance_planner.ingestion.types import PageExtraction

_TOC_DOT_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\s*$")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_PAGE_FURNITURE_RE = re.compile(r"^(?:page\s+\d+\s+of\s+\d+|\d{1,3}|non-confidential)$", re.IGNORECASE)

# Footnote zone: the run of lines that ends a page, all set in a font at least this many points
# smaller than the document's body text and all in the lower part of the page. In consolidated
# regulations this is amendment history ("Prior to its substitution, clause (u) read as ..."),
# i.e. wording that is no longer in force; elsewhere it is page furniture ("Page 3 of 6") or
# reference notes. None of it is operative rule text, so it is not indexed. Detection is by
# layout only, so it does not depend on how a particular issuer words its footnotes.
FOOTNOTE_SIZE_GAP = 1.0
FOOTNOTE_MIN_TOP = 0.4  # fraction of page height


def _line_size(line: dict) -> float:
    sizes: Counter[float] = Counter()
    for span in line.get("spans", []):
        sizes[round(span["size"], 1)] += len(span.get("text", "").strip()) or len(span.get("chars", []))
    return sizes.most_common(1)[0][0] if sizes else 0.0


def document_body_size(pdf: pymupdf.Document) -> float:
    """Most common font size by character count: the size of the document's body text."""
    sizes: Counter[float] = Counter()
    for page in pdf:
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []) if block.get("type") == 0 else []:
                for span in line.get("spans", []):
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


def footnote_start(lines: list[tuple[float, float]], body_size: float) -> int:
    """Index where the footnote zone begins in (top_fraction, font_size) lines sorted top to bottom."""
    start = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        top, size = lines[i]
        if size and size <= body_size - FOOTNOTE_SIZE_GAP and top >= FOOTNOTE_MIN_TOP:
            start = i
        else:
            break
    return start


def _extract_tables(page: pymupdf.Page) -> list[list[list[str]]]:
    extracted: list[list[list[str]]] = []
    try:
        finder = page.find_tables()
    except Exception:
        return extracted
    for tbl in finder.tables:
        cleaned = [
            [re.sub(r"\s+", " ", cell or "").strip() for cell in row]
            for row in tbl.extract()
            if any((cell or "").strip() for cell in row)
        ]
        if len(cleaned) >= 2:
            extracted.append(cleaned)
    return extracted


def _extract_single_pdf_page(page: pymupdf.Page, page_no: int, body_size: float = 0.0) -> PageExtraction:
    rects = strikethrough_rects(page)
    words = page.get_text("words")
    items: list[tuple[float, float, str]] = []
    sized: list[tuple[float, float, float, str]] = []  # (top, left, font size, text)

    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            chars = [
                ch["c"]
                for span in line.get("spans", [])
                for ch in span.get("chars", [])
                if not is_char_struck(ch["bbox"], rects)
            ]
            text_line = _MULTI_SPACE_RE.sub(" ", "".join(chars)).strip()
            if text_line:
                bbox = line["bbox"]
                sized.append((bbox[1], bbox[0], _line_size(line), text_line))

    sized.sort(key=lambda it: (round(it[0], 1), it[1]))
    height = page.rect.height or 1.0
    while sized and sized[-1][0] / height >= 0.85 and _PAGE_FURNITURE_RE.match(sized[-1][3]):
        sized.pop()
    if body_size:
        cut = footnote_start([(top / height, size) for top, _, size, _ in sized], body_size)
        sized = sized[:cut]
    items.extend((top, left, text) for top, left, _, text in sized)

    ocr_items, ocr_patches = extract_patch_ocr_items(page, words)
    items.extend(ocr_items)
    items.sort(key=lambda item: (round(item[0], 1), item[1]))

    lines = [item[2] for item in items]
    non_number_lines = [ln for ln in lines if not re.fullmatch(r"\d{1,3}", ln)]
    if sum(len(ln) for ln in non_number_lines) < 300:
        extra_lines = extract_low_text_page_ocr(page)
        if extra_lines:
            ocr_patches += 1
            lines.extend(ln for ln in extra_lines if ln not in lines)
            non_number_lines = [ln for ln in lines if not re.fullmatch(r"\d{1,3}", ln)]

    is_deleted = len(non_number_lines) == 0
    is_toc = sum(1 for ln in lines if _TOC_DOT_RE.search(ln)) >= 3
    tables = [] if is_deleted or is_toc else _extract_tables(page)

    return PageExtraction(
        page=page_no,
        text="\n".join(lines),
        tables=tables,
        ocr_patches=ocr_patches,
        is_toc=is_toc,
        is_deleted=is_deleted,
    )


def extract_pdf_pages(path: pathlib.Path) -> list[PageExtraction]:
    pdf = pymupdf.open(path)
    body = document_body_size(pdf)
    return [_extract_single_pdf_page(pdf[i], i + 1, body) for i in range(len(pdf))]
