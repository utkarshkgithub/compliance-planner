import pathlib
import re
import pymupdf

from compliance_planner.ingestion.ocr import extract_low_text_page_ocr, extract_patch_ocr_items
from compliance_planner.ingestion.redlines import is_char_struck, strikethrough_rects
from compliance_planner.ingestion.types import PageExtraction

_TOC_DOT_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\s*$")
_MULTI_SPACE_RE = re.compile(r" {2,}")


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


def _extract_single_pdf_page(page: pymupdf.Page, page_no: int) -> PageExtraction:
    rects = strikethrough_rects(page)
    words = page.get_text("words")
    items: list[tuple[float, float, str]] = []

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
                items.append((bbox[1], bbox[0], text_line))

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
    return [_extract_single_pdf_page(pdf[i], i + 1) for i in range(len(pdf))]
