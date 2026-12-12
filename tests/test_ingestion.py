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


def _page(text: str):
    from compliance_planner.ingestion.types import PageExtraction

    return PageExtraction(page=3, text=text, tables=[], ocr_patches=0, is_toc=False, is_deleted=False)


def test_plain_numbered_and_lettered_clauses_start_new_passages() -> None:
    filler = "The broker shall keep the control in force at all times and report on it to the exchange every quarter. " * 3
    text = "\n".join(
        [
            f"B. Standards around APIs without registering algo {filler}",
            f"1. Clients can use API connectivity only for automated trading. {filler}",
            f"2. The Threshold Order Per Second (TOPS) is initially set at not exceeding 10 orders per second. {filler}",
            f"(a) Orders below the threshold shall also be tagged as Algo. {filler}",
            f"h. All Retail Algorithms should be hosted on brokers' servers. {filler}",
            f"ii. surveillance on all algo orders. {filler}",
            f"a) For the purpose of provision of algo trading through APIs. {filler}",
            f"2 years of securities market experience is not a clause number. {filler}",
        ]
    )
    clauses = segment_page_clauses("doc", _page(text), min_chars=200)
    assert [c.section_ref for c in clauses] == ["B", "1", "2", "(a)", "h", "ii", "a)"]
    assert "10 orders per second" in clauses[2].text and "tagged as Algo" not in clauses[2].text
    assert clauses[-1].text.count("2 years of securities market experience") == 1  # stays with the clause before it
    assert all(c.page == 3 for c in clauses)


def test_short_clauses_stay_with_the_next_one_and_long_text_is_cut_at_a_sentence_end() -> None:
    short = segment_page_clauses("doc", _page("1. TWAP\n2. VWAP\n3. A clause that is long enough to stand alone. " + "More text. " * 30))
    assert len(short) == 1  # "1. TWAP" alone carries no meaning

    lines = [f"Sentence number {i} runs on without a clause number and ends here." if i % 3 else f"Line {i} stops in the middle of a" for i in range(60)]
    long = segment_page_clauses("doc", _page("\n".join(lines)), max_chars=600)
    assert len(long) > 2
    assert all(c.text.rstrip().endswith(".") for c in long[:-1])


def test_clause_cut_by_a_page_break_is_one_passage_citing_the_page_of_each_quote() -> None:
    from compliance_planner.index import Chunk, _join_page_breaks

    header = "National Stock Exchange of India Limited"
    p3_end = Chunk("d:p3:c1", "d.pdf", 3, "1", "1. If a client wishes to place orders at a speed exceeding the Threshold Order Per Second (OPS)")
    p4_start = Chunk("d:p4:c0", "d.pdf", 4, "p4", f"{header}\ni.e. 10 OPS, they must register their algorithm with each Exchange.")
    p4_next = Chunk("d:p4:c1", "d.pdf", 4, "2", "2. To register the algorithm, the client must provide the necessary details to the broker.")
    p5_new_clause = Chunk("d:p5:c0", "d.pdf", 5, "3", "3. A new clause starts on this page.")
    joined = _join_page_breaks([p3_end, p4_start, p4_next, p5_new_clause], header)

    assert [c.id for c in joined] == ["d:p3:c1", "d:p4:c1", "d:p5:c0"]
    merged = joined[0]
    assert merged.pages == [3, 4] and header not in merged.text
    assert merged.page_at(merged.text.index("exceeding")) == 3
    assert merged.page_at(merged.text.index("10 OPS")) == 4

    ended = Chunk("d:p3:c1", "d.pdf", 3, "1", "1. This clause ends on its own page.")
    assert len(_join_page_breaks([ended, p4_start], header)) == 2  # a finished sentence is not joined


def test_passages_carry_the_section_title_in_force_for_search() -> None:
    from compliance_planner.index import Chunk, _with_headings

    chunks = [
        Chunk("d:p3:c0", "d.pdf", 3, "9", "9. An annexure may be specified.\nB. Standards around APIs without registering algo\n1. Clients can use API connectivity."),
        Chunk("d:p3:c1", "d.pdf", 3, "2", "2. The Threshold Order Per Second (TOPS) is initially set at not exceeding 10 orders per second."),
        Chunk("d:p4:c0", "d.pdf", 4, "C", "C. Standards for clients generated registered algos\n1. If a client wishes to exceed 10 OPS."),
        Chunk("d:p4:c1", "d.pdf", 4, "I", "I. In exercise of the powers conferred by sub-section (1) of section 12\nof the Act, the Board hereby makes rules."),
    ]
    assert [c.heading for c in _with_headings(chunks)] == [
        "",  # the title appears inside this passage, after its start
        "B. Standards around APIs without registering algo",
        "C. Standards for clients generated registered algos",
        "C. Standards for clients generated registered algos",  # a wrapped sentence is not a title
    ]


def test_pdf_01_footnotes_and_page_footers_are_stripped() -> None:
    from compliance_planner.index import _join_page_breaks, _running_header, Chunk

    pages = extract_pdf_pages(DOCS_DIR / "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf")
    for p in pages:
        assert f"Page {p.page} of 6" not in p.text
    assert "A secure authorization framework" not in pages[2].text
    assert "Execution Algos or White Box Algos are automated" not in pages[4].text

    hdr = _running_header([[ln for ln in p.text.splitlines() if ln.strip()] for p in pages])
    raw = [Chunk(c.clause_id, "01.pdf", c.page, c.section_ref, c.text) for p in pages for c in segment_page_clauses("01", p) if not c.is_deleted and not c.is_toc and c.text.strip()]
    joined = _join_page_breaks(raw, hdr)
    joined_text = "\n".join(c.text for c in joined)
    assert "place algo orders with Brokers through API, shall require to be empaneled with Exchanges" in " ".join(joined_text.split())
    assert "maintain a detailed research report for the new algo" in " ".join(joined_text.split())


def test_numbered_and_section_headings_are_captured_for_search() -> None:
    from compliance_planner.index import Chunk, _with_headings

    chunks = [
        Chunk("05:p4:c0", "05.pdf", 4, "4", "4.\nChronology to be followed for registration of an Algo:\n4.1.\nEmpanelment of Vendor"),
        Chunk("05:p4:c1", "05.pdf", 4, "4.1.1", "4.1.1. Already Empanelled Vendor of Exchange - Empanelment not required"),
        Chunk("11:p64:c0", "11.pdf", 64, "15", "Section 15: Empanelment of Algo Provider\n15.1. Procedure for empanelment"),
        Chunk("11:p64:c1", "11.pdf", 64, "15.1.1", "15.1.1. The Algo Provider shall make an application."),
    ]
    assert [c.heading for c in _with_headings(chunks)] == [
        "4. Chronology to be followed for registration of an Algo",
        "4.1. Empanelment of Vendor",
        "Section 15: Empanelment of Algo Provider",
        "15.1. Procedure for empanelment",
    ]


def test_oversized_tables_are_emitted_as_separate_bounded_chunks() -> None:
    from compliance_planner.ingestion.types import PageExtraction

    long_rows = [[f"ColA_{i}", f"ColB_{i}_" + ("x" * 60)] for i in range(30)]
    page = PageExtraction(page=2, text="2.2. Summary of categories.\nAll brokers shall classify orders as follows.", tables=[long_rows], ocr_patches=0, is_toc=False, is_deleted=False)
    clauses = segment_page_clauses("doc", page, max_chars=800)
    assert len(clauses) >= 3
    assert "[TABLES]" not in clauses[0].text
    assert all(len(c.text) <= 900 for c in clauses)
    assert clauses[1].text.startswith("[TABLES]\nColA_0 | ColB_0_") and clauses[2].text.startswith("[TABLES]\nColA_0 | ColB_0_")


def test_deep_numbered_clause_is_indexed_with_its_parent_clause_openings() -> None:
    from compliance_planner.index import Chunk, _with_paths

    chunks = [
        Chunk("d:p8:c1", "d.pdf", 8, "7.3.2", "7.3.2.\nRegistration of Algo product:\n7.3.2.1. Type of Algo - Whitebox or Blackbox\n7.3.2.1.2. In case of Blackbox algo, documents to be submitted:"),
        Chunk("d:p8:c2", "d.pdf", 8, "7.3.2.1.2.1", "7.3.2.1.2.1. Registration certificate as a Research Analyst"),
        Chunk("d:p9:c0", "d.pdf", 9, "p9", "Text that does not start with a clause number."),
    ]
    out = _with_paths(chunks)
    assert out[1].path == (
        "7.3.2 Registration of Algo product: > 7.3.2.1 Type of Algo - Whitebox or Blackbox"
        " > 7.3.2.1.2 In case of Blackbox algo, documents to be submitted:"
    )
    assert out[2].path == ""
