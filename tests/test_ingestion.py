import pathlib

from compliance_planner.ingestion import extract_docx_pages, extract_pdf_pages, segment_page_clauses

DOCS_DIR = pathlib.Path(__file__).resolve().parents[1] / "documents"


def test_pdf_03_ocr_patch_recovery() -> None:
    pages = extract_pdf_pages(DOCS_DIR / "03_NSE_2025-05-05_Implementation-Standards.pdf")
    assert len(pages) == 6
    p3 = pages[2].text
    assert "shall also be tagged as ‘Algo’" in p3 or "shall also be tagged as 'Algo'" in p3
    assert "Tech savvy retail investors" in pages[3].text
    assert sum(p.ocr_patches for p in pages) >= 7


def test_pdf_16_redlines_and_deleted_pages() -> None:
    pages = extract_pdf_pages(DOCS_DIR / "16_SEBI_2026-06_Trading-Software-and-2FA.pdf")
    assert len(pages) == 244
    assert pages[1].is_toc is True
    assert "4642" not in pages[1].text
    assert "Client Broker Relationship" not in pages[4].text
    assert pages[5].is_deleted is True
    assert "Network Security Protocols" in pages[6].text
    assert sum(1 for p in pages if p.is_deleted) >= 50


def test_docx_pagination_and_segmentation() -> None:
    pages_06 = extract_docx_pages(DOCS_DIR / "06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria.docx")
    pages_07 = extract_docx_pages(DOCS_DIR / "07_NSE_2025-07-22_Annexure-9_Client-Terms.docx")
    assert len(pages_06) == 1
    assert len(pages_07) == 2

    clauses = segment_page_clauses(
        "08_NSE_2025-09-19_Corrigendum",
        extract_pdf_pages(DOCS_DIR / "08_NSE_2025-09-19_Corrigendum.pdf")[0],
    )
    assert clauses
    assert all(c.page == 1 for c in clauses)
    assert [c.clause_id for c in clauses] == [f"08_NSE_2025-09-19_Corrigendum:p1:c{i}" for i in range(len(clauses))]

