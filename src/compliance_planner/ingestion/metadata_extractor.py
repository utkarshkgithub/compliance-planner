from datetime import datetime
import pathlib
import re

from compliance_planner.models.corpus import AuthorityEdge, DocumentMeta, PageExtraction

_CIRCULAR_CANDIDATE_RE = re.compile(
    r"\b[A-Z]{2,10}(?:-[A-Za-z0-9]+)*(?:/[A-Za-z0-9()-]+){2,8}\b"
)

_LONG_DATE_RE = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}",
    re.IGNORECASE,
)
_FILENAME_DATE_RE = re.compile(r"(\d{4}-\d{2}(?:-\d{2})?)")
_WEF_RE = re.compile(
    r"(?:w\.e\.f\.|with effect from)\s+("
    r"\d{2}-\d{2}-\d{4}"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}"
    r")",
    re.IGNORECASE,
)
_ANNEXURE_RE = re.compile(r"\bAnnexure\s+([IVX]+|\d+)\b", re.IGNORECASE)
_ROMAN_TO_INT = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "IX": "9"}
_TITLE_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "into",
    "dated",
    "circular",
    "master",
    "regulations",
    "securities",
    "exchange",
    "board",
    "india",
    "sebi",
    "nse",
    "amended",
    "upto",
    "chapter",
    "annexure",
    "guidelines",
    "safer",
    "participation",
    "investors",
    "frequently",
    "asked",
    "questions",
    "faqs",
}


def find_circular_identifiers(text: str) -> list[str]:
    found: list[str] = []
    for raw in _CIRCULAR_CANDIDATE_RE.findall(text):
        up = raw.upper()
        if not any(ch.isdigit() for ch in up):
            continue
        if "HTTP" in up or "ENIT" in up or up.endswith(".JSP"):
            continue
        found.append(up)
    return found


def discover_documents(docs_dir: str | pathlib.Path) -> list[pathlib.Path]:
    root = pathlib.Path(docs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {root}")
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".docx"}
    )


def _parse_date_to_iso(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip())
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _date_from_filename(filename: str) -> str:
    match = _FILENAME_DATE_RE.search(filename)
    if not match:
        return ""
    raw = match.group(1)
    return f"{raw}-01" if len(raw) == 7 else raw


def _detect_issuer(first_page_text: str, filename: str) -> str:
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
    letterhead = "\n".join(lines[:4]).upper()
    if "NATIONAL STOCK EXCHANGE" in letterhead or "NSE/" in letterhead:
        return "NSE"
    if "SECURITIES AND EXCHANGE BOARD OF INDIA" in letterhead or "SEBI/" in letterhead or "RAASB" in letterhead:
        return "SEBI"
    upper_name = filename.upper()
    if "NSE" in upper_name:
        return "NSE"
    if "SEBI" in upper_name:
        return "SEBI"
    top = "\n".join(lines[:10]).upper()
    if "EXCHANGE" in top:
        return "NSE"
    return "UNKNOWN"


def _extract_title(first_page_text: str, filename: str) -> str:
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
    for idx, ln in enumerate(lines[:25]):
        low = ln.lower()
        if low.startswith(("sub:", "subject:")):
            title = ln.split(":", 1)[1].strip()
            if idx + 1 < len(lines) and len(title) < 90 and not lines[idx + 1].lower().startswith(("this ", "1.", "for ")):
                title = f"{title} {lines[idx + 1]}"
            return re.sub(r"\s+", " ", title).strip()
        if "consolidated circular for" in low:
            return ln
        if low.startswith(("annexure ", "chapter ", "frequently asked questions")):
            return ln
        if "regulations, 20" in low:
            prev = lines[idx - 1] if idx > 0 else ""
            return f"{prev} {ln}".strip() if "securities and exchange" in prev.lower() else ln
    return pathlib.Path(filename).stem


def _topic_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z]{4,}", text.lower())
        if tok not in _TITLE_STOPWORDS
    }


def _normalize_series_key(title: str, regulation_id: str) -> str:
    if regulation_id:
        return regulation_id.upper()
    low = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    if "consolidated circular" in low or "regulations 20" in low or "master circular" in low:
        return low
    return ""


def _normalize_annexure(label: str) -> str:
    up = label.upper()
    return _ROMAN_TO_INT.get(up, up)


def extract_document_meta(
    path: pathlib.Path,
    pages: list[PageExtraction],
) -> DocumentMeta:
    doc_id = path.stem
    first_text = pages[0].text if pages else ""
    head_lines = [ln.strip() for ln in first_text.splitlines()[:25] if ln.strip()]
    head = "\n".join(head_lines)

    issuer = _detect_issuer(first_text, path.name)
    title = _extract_title(first_text, path.name)
    is_annexure = title.lower().startswith("annexure")

    header_zone_lines: list[str] = []
    for ln in head_lines[:15]:
        if re.match(r"^(?:1\.|Background:|This is with reference)", ln, re.IGNORECASE):
            break
        header_zone_lines.append(ln)
    header_zone = "\n".join(header_zone_lines)

    circ_matches = [] if is_annexure else find_circular_identifiers(header_zone)
    circular_no = ""
    regulation_id = ""
    is_regulation_doc = "regulations, 20" in title.lower()
    for up in circ_matches:
        if is_regulation_doc and not regulation_id:
            regulation_id = up
        elif not circular_no:
            circular_no = up

    if not circular_no and regulation_id:
        circular_no = regulation_id

    issued_date = ""
    amended_match = re.search(
        r"Amended upto\s+(" + _LONG_DATE_RE.pattern + r")",
        head,
        re.IGNORECASE,
    )
    if amended_match:
        issued_date = _parse_date_to_iso(amended_match.group(1))
    if not issued_date:
        for idx, ln in enumerate(header_zone_lines):
            prev_ln = header_zone_lines[idx - 1].lower() if idx > 0 else ""
            if "dated" in ln.lower() or prev_ln.rstrip().endswith("dated"):
                continue
            dm = _LONG_DATE_RE.search(ln)
            if dm:
                issued_date = _parse_date_to_iso(dm.group(0))
                if issued_date:
                    break
    if not issued_date:
        issued_date = _date_from_filename(path.name)

    all_text = "\n".join(p.text for p in pages[:3] if not p.is_deleted)
    wef_dates = [_parse_date_to_iso(m.group(1)) for m in _WEF_RE.finditer(all_text)]
    wef_dates = [d for d in wef_dates if d]
    effective_date = max(wef_dates) if wef_dates else issued_date
    if issued_date and (not effective_date or effective_date < issued_date):
        effective_date = issued_date

    series_key = _normalize_series_key(title, regulation_id)

    return DocumentMeta(
        doc_id=doc_id,
        filename=path.name,
        title=title,
        issuer=issuer,
        circular_no=circular_no,
        regulation_id=series_key,
        issued_date=issued_date,
        effective_date=effective_date,
        status="active",
    )


def infer_authority_graph(
    metas: list[DocumentMeta],
    pages_by_doc: dict[str, list[PageExtraction]],
) -> tuple[list[DocumentMeta], list[AuthorityEdge], dict[str, str]]:
    status_map: dict[str, str] = {m.doc_id: "active" for m in metas}
    edges: dict[tuple[str, str, str, str], AuthorityEdge] = {}

    def _add_edge(src: str, dst: str, etype: str, scope: str, eff: str, note: str) -> None:
        if src == dst:
            return
        key = (src, dst, etype, scope)
        if key not in edges:
            edges[key] = AuthorityEdge(src, dst, etype, scope, eff, note)

    by_series: dict[str, list[DocumentMeta]] = {}
    for m in metas:
        if m.regulation_id:
            by_series.setdefault(m.regulation_id, []).append(m)

    for series_key, group in by_series.items():
        if len(group) >= 2:
            ordered = sorted(group, key=lambda x: x.issued_date, reverse=True)
            newest = ordered[0]
            for older in ordered[1:]:
                if older.issued_date < newest.issued_date:
                    status_map[older.doc_id] = "superseded"
                    _add_edge(
                        newest.doc_id,
                        older.doc_id,
                        "SUPERSEDES",
                        "full",
                        newest.effective_date,
                        f"{newest.filename} supersedes older {older.filename} ({series_key})",
                    )

    circular_index: dict[str, str] = {}
    for m in sorted(metas, key=lambda x: x.issued_date):
        if m.circular_no and m.circular_no != m.regulation_id:
            if status_map[m.doc_id] != "superseded" or m.circular_no not in circular_index:
                circular_index[m.circular_no.upper()] = m.doc_id

    for m in metas:
        if status_map[m.doc_id] == "superseded":
            continue
        p1 = pages_by_doc[m.doc_id][0].text if pages_by_doc.get(m.doc_id) else ""
        low_p1 = p1.lower()
        if "frequently asked questions" in low_p1 or "in the event of any difference" in low_p1:
            status_map[m.doc_id] = "subordinate"
            faq_tokens = _topic_tokens(f"{m.title} {p1[:1200]}")
            for other in metas:
                if other.doc_id == m.doc_id or status_map[other.doc_id] == "superseded":
                    continue
                other_tokens = _topic_tokens(other.title)
                if len(faq_tokens & other_tokens) >= 2 and not other.title.lower().startswith("annexure"):
                    _add_edge(
                        m.doc_id,
                        other.doc_id,
                        "SUBORDINATE_TO",
                        "faq",
                        m.effective_date,
                        "FAQ disclaimer states circular provisions prevail on inconsistency",
                    )

    annexure_docs: dict[str, list[DocumentMeta]] = {}
    for m in metas:
        am = _ANNEXURE_RE.search(m.title)
        if am and "annexure" in m.title.lower()[:25]:
            annexure_docs.setdefault(_normalize_annexure(am.group(1)), []).append(m)

    for m in metas:
        if status_map[m.doc_id] == "superseded":
            continue
        pages = pages_by_doc.get(m.doc_id, [])
        if not pages:
            continue
        front_text = "\n".join(p.text for p in pages[:3] if not p.is_deleted)
        full_text = "\n".join(p.text for p in pages if not p.is_deleted)
        low_front = front_text.lower()

        if "consolidated circular" in m.title.lower() or "master circular" in m.title.lower():
            tail_text = "\n".join(p.text for p in pages[-10:] if not p.is_deleted)
            for ref in find_circular_identifiers(tail_text):
                target_id = circular_index.get(ref)
                if target_id and target_id != m.doc_id and status_map[target_id] != "superseded":
                    _add_edge(
                        m.doc_id,
                        target_id,
                        "CONSOLIDATES",
                        "appendix",
                        m.effective_date,
                        f"Listed in consolidation appendix via {ref}",
                    )
                    target_date = next(x.issued_date for x in metas if x.doc_id == target_id)
                    for other in metas:
                        if (
                            other.doc_id != target_id
                            and other.issued_date == target_date
                            and "annexure" in other.title.lower()
                            and other.issuer == m.issuer
                        ):
                            _add_edge(
                                m.doc_id,
                                other.doc_id,
                                "CONSOLIDATES",
                                "annexure",
                                m.effective_date,
                                f"Annexures accompanying consolidated circular {ref}",
                            )

        is_amending = status_map[m.doc_id] != "subordinate" and any(
            kw in low_front
            for kw in (
                "corrigendum",
                "shall stand revised",
                "extension of timeline",
                "in partial modification",
                "compliance with the guidelines",
                "clarification",
                "addendum",
            )
        )
        if is_amending:
            referenced_ids: set[str] = set()
            for ref in find_circular_identifiers(front_text):
                tid = circular_index.get(ref)
                if tid and tid != m.doc_id and status_map[tid] != "superseded":
                    referenced_ids.add(tid)
            src_topics = _topic_tokens(m.title)
            for dm in _LONG_DATE_RE.finditer(front_text):
                ref_iso = _parse_date_to_iso(dm.group(0))
                if ref_iso and ref_iso < m.issued_date:
                    for other in metas:
                        if (
                            other.issued_date == ref_iso
                            and other.issuer == m.issuer
                            and status_map[other.doc_id] != "superseded"
                            and (src_topics & _topic_tokens(other.title))
                        ):
                            referenced_ids.add(other.doc_id)
            for am in _ANNEXURE_RE.finditer(front_text):
                norm = _normalize_annexure(am.group(1))
                for cand in annexure_docs.get(norm, []):
                    if cand.doc_id != m.doc_id and cand.issued_date <= m.issued_date:
                        referenced_ids.add(cand.doc_id)
            for tid in referenced_ids:
                if status_map[tid] == "active":
                    status_map[tid] = "amended_in_part"
                _add_edge(
                    m.doc_id,
                    tid,
                    "AMENDS_IN_PART",
                    "provision_update",
                    m.effective_date,
                    f"{m.filename} amends or updates {tid}",
                )

        if "regulations" in m.title.lower():
            m_topics = _topic_tokens(m.title)
            for other in metas:
                if (
                    other.doc_id != m.doc_id
                    and status_map[other.doc_id] != "superseded"
                    and "master circular" in other.title.lower()
                    and other.issuer == m.issuer
                    and (m_topics & _topic_tokens(other.title))
                    and m.effective_date > other.issued_date
                ):
                    if status_map[other.doc_id] == "active":
                        status_map[other.doc_id] = "amended_in_part"
                    _add_edge(
                        m.doc_id,
                        other.doc_id,
                        "AMENDS_IN_PART",
                        "subsequent_regulation_amendment",
                        m.effective_date,
                        f"Newer regulation effective {m.effective_date} may override earlier Master Circular",
                    )

        if "annexure" in m.title.lower():
            for ref in find_circular_identifiers(full_text[:2000]):
                tid = circular_index.get(ref)
                if tid and tid != m.doc_id and status_map[tid] != "superseded":
                    _add_edge(
                        m.doc_id,
                        tid,
                        "IMPLEMENTS",
                        "annexure",
                        m.effective_date,
                        f"Annexure referencing {ref}",
                    )

    updated_metas = [
        DocumentMeta(
            doc_id=m.doc_id,
            filename=m.filename,
            title=m.title,
            issuer=m.issuer,
            circular_no=m.circular_no,
            regulation_id=m.regulation_id,
            issued_date=m.issued_date,
            effective_date=m.effective_date,
            status=status_map[m.doc_id],
        )
        for m in metas
    ]
    return updated_metas, list(edges.values()), circular_index
