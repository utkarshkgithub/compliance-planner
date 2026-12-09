"""Deterministic citation check: a quote must actually appear in the chunk it cites."""

from difflib import SequenceMatcher
import re

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_WS_RE = re.compile(r"\s+")

MIN_QUOTE_CHARS = 12
FUZZY_THRESHOLD = 0.9


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.translate(_QUOTE_CHARS)).strip().lower()


def match_quote(quote: str, source_text: str) -> str | None:
    """Return the verbatim span of source_text that the quote corresponds to, or None.

    Exact match after normalising whitespace/quote marks/case; otherwise a fuzzy match that
    tolerates PDF-extraction noise (hyphenation, stray characters) when >= 90% of the quote's
    characters line up in order. The returned span is always copied from the source, so the
    API never shows a quote the document does not contain.
    """
    q = _norm(quote).strip(" .\"'…")
    if len(q) < MIN_QUOTE_CHARS:
        return None
    flat = _WS_RE.sub(" ", source_text.translate(_QUOTE_CHARS)).strip()
    low = flat.lower()

    pos = low.find(q)
    if pos != -1:
        return flat[pos : pos + len(q)]

    blocks = [b for b in SequenceMatcher(None, low, q, autojunk=False).get_matching_blocks() if b.size >= 3]
    if not blocks:
        return None
    matched = sum(b.size for b in blocks)
    start, end = blocks[0].a, blocks[-1].a + blocks[-1].size
    span_ok = (end - start) <= len(q) * 1.3
    if matched / len(q) >= FUZZY_THRESHOLD and span_ok:
        return flat[start:end]
    return None
