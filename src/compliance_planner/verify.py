"""Deterministic citation check: a quote must actually appear in the chunk it cites."""

import re

from rapidfuzz import fuzz

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_WS_RE = re.compile(r"\s+")
_ELLIPSIS_RE = re.compile(r"\s*(?:\.{3,}|…)\s*")

MIN_QUOTE_CHARS = 12  # a quote (all its parts together) must carry at least this much text
MIN_PART_CHARS = 4  # parts shorter than this (e.g. a list marker "a.") are ignored
FUZZY_THRESHOLD = 90  # rapidfuzz score (0-100) for a part to count as present


def _flat(text: str) -> str:
    return _WS_RE.sub(" ", text.translate(_QUOTE_CHARS)).strip()


def _find_part(part: str, low: str, start: int) -> tuple[int, int] | None:
    """Locate one quote part in the (lower-cased) source at or after `start`."""
    pos = low.find(part, start)
    if pos != -1:
        return pos, pos + len(part)
    hay = low[start:]
    if len(hay) < len(part) * 0.9:
        return None
    # Local alignment: the best-matching window of the source, not an alignment against the
    # whole chunk (which scatters matches and rejects near-verbatim quotes).
    al = fuzz.partial_ratio_alignment(part, hay, score_cutoff=FUZZY_THRESHOLD)
    if al is None:
        return None
    return start + al.dest_start, start + al.dest_end


def match_quote(quote: str, source_text: str) -> str | None:
    """Return the verbatim text of source_text that the quote corresponds to, or None.

    Matching ignores case, whitespace and curly/straight quote marks, and tolerates small
    PDF-extraction noise (>= 90% local similarity). A quote shortened with an ellipsis is
    accepted when every part appears in the source, in order. The returned text is always
    copied from the source (parts joined by " … "), so the API never shows words the
    document does not contain.
    """
    parts = [p.lower().strip(" .\"'") for p in _ELLIPSIS_RE.split(_flat(quote))]
    parts = [p for p in parts if len(p) >= MIN_PART_CHARS]
    if not parts or sum(len(p) for p in parts) < MIN_QUOTE_CHARS:
        return None
    flat = _flat(source_text)
    low = flat.lower()

    spans: list[str] = []
    cursor = 0
    for part in parts:
        found = _find_part(part, low, cursor)
        if found is None:
            return None
        a, b = found
        spans.append(flat[a:b].strip())
        cursor = b
    return " … ".join(spans)
