import pathlib

import pytest

from compliance_planner.precedence import load_manifest

DOCS = pathlib.Path(__file__).resolve().parents[1] / "documents"


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(DOCS / "manifest.yaml")


def test_manifest_covers_every_document_exactly(manifest) -> None:
    on_disk = {p.name for p in DOCS.iterdir() if p.suffix.lower() in {".pdf", ".docx"}}
    assert set(manifest.docs) == on_disk


def test_superseded_versions_are_out_of_force(manifest) -> None:
    assert not manifest.in_force("13_SEBI_RA-Regulations_as-of-2025-11-25.pdf")
    assert not manifest.in_force("10_NSE_2025-04-29_Trading-Software-Circular.pdf")
    assert manifest.in_force("14_SEBI_RA-Regulations_as-of-2026-10-10.pdf")


def test_annotation_names_the_amending_document(manifest) -> None:
    note = manifest.annotation("06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria.docx")
    assert "08_NSE_2025-09-19_Corrigendum.pdf" in note
    assert "prevails" in note


def test_relied_on_names_what_a_document_replaces_or_amends(manifest) -> None:
    note = manifest.relied_on("11_NSE_2026-04-30_Trading-Software-Circular.pdf")
    assert "NSE/INVG/73992" in note and "replaces" in note and "NSE/MSD/67753" in note
    assert "amends" in manifest.relied_on("12_NSE_2026-11-20_Static-IP-Undertaking.pdf")
    assert manifest.relied_on("03_NSE_2025-05-05_Implementation-Standards.pdf") is None
    assert manifest.relied_on("10_NSE_2025-04-29_Trading-Software-Circular.pdf") is None


def test_unknown_reference_is_rejected(tmp_path) -> None:
    bad = tmp_path / "m.yaml"
    bad.write_text(
        "as_of: 2026-01-01\ndocuments:\n"
        "  - {file: a.pdf, issuer: X, kind: circular, date: 2026-01-01, title: t,"
        " amended_by: [{file: missing.pdf, scope: s}]}\n"
    )
    with pytest.raises(ValueError, match="missing.pdf"):
        load_manifest(bad)


def test_tracked_changes_document_is_citable_but_flagged_uncertain(manifest) -> None:
    doc = "16_SEBI_2026-06_Trading-Software-and-2FA.pdf"
    assert manifest.in_force(doc) and manifest.uncertain(doc)
    assert "STATUS UNCERTAIN" in manifest.annotation(doc)
    assert not manifest.uncertain("11_NSE_2026-04-30_Trading-Software-Circular.pdf")


def test_as_of_date_filters_future_docs_and_restores_prior_versions() -> None:
    past = load_manifest(DOCS / "manifest.yaml", as_of_date="2025-08-01")
    assert past.as_of == "2025-08-01"
    # 2025 NNF circular is in force before the 2026 replacement existed
    assert past.in_force("10_NSE_2025-04-29_Trading-Software-Circular.pdf")
    assert not past.in_force("11_NSE_2026-04-30_Trading-Software-Circular.pdf")
    # 2026 amendment to 03_NSE does not show up before its effective date
    assert "12_NSE_2026-11-20_Static-IP-Undertaking.pdf" not in past.annotation("03_NSE_2025-05-05_Implementation-Standards.pdf")


def test_bad_manifest_and_as_of_date_give_clear_errors(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="MANIFEST_PATH"):
        load_manifest(tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match="invalid as_of date"):
        load_manifest(DOCS / "manifest.yaml", as_of_date="bad-date")


def test_as_of_must_be_a_plain_calendar_date(tmp_path) -> None:
    import shutil

    from compliance_planner.precedence import load_manifest

    m = tmp_path / "manifest.yaml"
    shutil.copy("documents/manifest.yaml", m)
    for bad in ("20250801", "2025-W31-5"):
        with pytest.raises(ValueError, match="as_of"):
            load_manifest(m, as_of_date=bad)


def test_a_consolidated_circular_inherits_only_later_amendments_of_what_it_repeats(tmp_path) -> None:
    (tmp_path / "m.yaml").write_text("""
as_of: 2026-12-01
documents:
  - {file: a.pdf, issuer: X, kind: circular, date: 2025-01-01, title: A, amended_by: [{file: early.pdf, scope: old fix}, {file: late.pdf, scope: new rule}]}
  - {file: early.pdf, issuer: X, kind: circular, date: 2025-06-01, title: Early}
  - {file: late.pdf, issuer: X, kind: circular, date: 2026-09-01, title: Late}
  - {file: consolidated.pdf, issuer: X, kind: consolidated_circular, date: 2026-01-01, title: C, reproduces: [a.pdf]}
""")
    m = load_manifest(tmp_path / "m.yaml")
    assert [a.by for a in m.docs["consolidated.pdf"].amended_by] == ["late.pdf"]  # early.pdf is already in its text
    assert "amended by late.pdf (new rule" in m.annotation("consolidated.pdf")


def test_the_real_consolidated_circular_carries_the_later_static_ip_restriction() -> None:
    m = load_manifest(pathlib.Path(__file__).resolve().parents[1] / "documents" / "manifest.yaml")
    assert "12_NSE_2026-11-20_Static-IP-Undertaking.pdf" in m.annotation("11_NSE_2026-04-30_Trading-Software-Circular.pdf")
