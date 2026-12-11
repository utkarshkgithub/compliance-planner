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



def test_footnote_zone_is_detected_by_layout_not_wording() -> None:
    from compliance_planner.ingestion.pdf_extractor import footnote_start

    body = 12.0
    page = [(0.08, 12.0), (0.5, 12.0), (0.6, 10.0), (0.7, 10.0), (0.92, 11.0)]  # body, body, notes, footer
    assert footnote_start(page, body) == 2
    # small text high on the page (e.g. a table) is not a footnote, and body text after it ends the zone
    assert footnote_start([(0.1, 10.0), (0.3, 12.0)], body) == 2
    assert footnote_start([(0.5, 10.0), (0.6, 12.0), (0.7, 10.0)], body) == 2
    assert footnote_start([(0.5, 12.0)], 0.0) == 1  # no body size known: nothing removed


def test_docx_paragraph_split_by_a_page_break_keeps_each_half_on_its_page(tmp_path) -> None:
    import docx
    from docx.oxml import OxmlElement

    from compliance_planner.ingestion.docx_extractor import extract_docx_pages

    d = docx.Document()
    d.add_paragraph("Opening clause on page one.")
    para = d.add_paragraph("The client is responsible for data that is")
    run = para.add_run()
    run._r.append(OxmlElement("w:lastRenderedPageBreak"))
    run._r.append(OxmlElement("w:t"))
    run._r[-1].text = " inaccurate or incomplete."
    path = tmp_path / "split.docx"
    d.save(path)

    pages = extract_docx_pages(path)
    assert [p.page for p in pages] == [1, 2]
    assert "responsible for data that is" in pages[0].text
    assert pages[1].text == "inaccurate or incomplete."
