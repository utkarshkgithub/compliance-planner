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


def _flat_with_positions(text: str) -> tuple[str, list[int]]:
    """`_flat(text)` plus, for every character of it, its index in `text`."""
    chars: list[str] = []
    positions: list[int] = []
    pending_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            pending_space = bool(chars)
            continue
        if pending_space:
            chars.append(" ")
            positions.append(i - 1)
            pending_space = False
        chars.append(ch.translate(_QUOTE_CHARS))
        positions.append(i)
    return "".join(chars), positions


def locate_quote(quote: str, source_text: str) -> tuple[str, int] | None:
    """Like `match_quote`, and also the index in source_text where the matched text starts."""
    parts = [p.lower().strip(" .\"'") for p in _ELLIPSIS_RE.split(_flat(quote))]
    parts = [p for p in parts if len(p) >= MIN_PART_CHARS]
    if not parts or sum(len(p) for p in parts) < MIN_QUOTE_CHARS:
        return None
    flat, positions = _flat_with_positions(source_text)
    low = flat.lower()

    spans: list[str] = []
    start: int | None = None
    cursor = 0
    for part in parts:
        found = _find_part(part, low, cursor)
        if found is None:
            return None
        a, b = found
        span = flat[a:b]
        lead = len(span) - len(span.lstrip())
        if start is None:
            start = positions[min(a + lead, len(positions) - 1)]
        spans.append(span.strip())
        cursor = b
    return " … ".join(spans), start if start is not None else 0


def match_quote(quote: str, source_text: str) -> str | None:
    """Return the verbatim text of source_text that the quote corresponds to, or None.

    Matching ignores case, whitespace and curly/straight quote marks, and tolerates small
    PDF-extraction noise (>= 90% local similarity). A quote shortened with an ellipsis is
    accepted when every part appears in the source, in order. The returned text is always
    copied from the source (parts joined by " … "), so the API never shows words the
    document does not contain.
    """
    found = locate_quote(quote, source_text)
    return found[0] if found else None
