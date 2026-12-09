import pathlib

from compliance_planner.ingestion import (
    discover_documents,
    extract_circular_refs,
    extract_document_meta,
    extract_docx_pages,
    extract_pdf_pages,
    infer_authority_graph,
    segment_page_clauses,
)

DOCS_DIR = pathlib.Path("documents")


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
    circular_index = {"SEBI/HO/MIRSD/MIRSD-POD/P/CIR/2025/0000013": "01_SEBI_2025-02-04_Retail-Algo-Framework"}
    refs = extract_circular_refs(clauses[0].text, "08_NSE_2025-09-19_Corrigendum", circular_index)
    assert any(doc.startswith("01_") for doc, _ in refs)


def test_dynamic_metadata_and_authority_inference() -> None:
    targets = [
        DOCS_DIR / "06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria.docx",
        DOCS_DIR / "08_NSE_2025-09-19_Corrigendum.pdf",
        DOCS_DIR / "09_NSE_2025-11-03_Retail-Algo-FAQ.pdf",
        DOCS_DIR / "10_NSE_2025-04-29_Trading-Software-Circular.pdf",
        DOCS_DIR / "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
        DOCS_DIR / "13_SEBI_RA-Regulations_as-of-2025-11-25.pdf",
        DOCS_DIR / "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf",
        DOCS_DIR / "15_SEBI_2026-02-06_RA-Master-Circular.pdf",
    ]
    assert len(discover_documents(DOCS_DIR)) == 16
    metas = []
    pages_by_doc = {}
    for p in targets:
        pages = extract_pdf_pages(p) if p.suffix == ".pdf" else extract_docx_pages(p)
        meta = extract_document_meta(p, pages)
        metas.append(meta)
        pages_by_doc[meta.doc_id] = pages

    updated, edges, _ = infer_authority_graph(metas, pages_by_doc)
    by_id = {m.doc_id: m for m in updated}
    assert by_id["10_NSE_2025-04-29_Trading-Software-Circular"].status == "superseded"
    assert by_id["13_SEBI_RA-Regulations_as-of-2025-11-25"].status == "superseded"
    assert by_id["09_NSE_2025-11-03_Retail-Algo-FAQ"].status == "subordinate"
    assert by_id["06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria"].issuer == "NSE"
    assert any(
        e.src_doc.startswith("11_") and e.dst_doc.startswith("10_") and e.edge_type == "SUPERSEDES"
        for e in edges
    )
    assert any(
        e.src_doc.startswith("14_") and e.dst_doc.startswith("13_") and e.edge_type == "SUPERSEDES"
        for e in edges
    )
    assert any(
        e.src_doc.startswith("08_") and e.dst_doc.startswith("06_") and e.edge_type == "AMENDS_IN_PART"
        for e in edges
    )
    assert any(
        e.src_doc.startswith("14_") and e.dst_doc.startswith("15_") and e.edge_type == "AMENDS_IN_PART"
        for e in edges
    )
