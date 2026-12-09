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
