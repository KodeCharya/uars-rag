"""Text helpers shared by retrieval, verification, claims, and metrics."""

from __future__ import annotations

import re
import unicodedata

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_WS_RE = re.compile(r"\s+")

STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does doing for from
    had has have having he her here hers herself him himself his how i if in into
    is it its itself just me more most my myself no nor not of off on once only
    or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through
    to too under until up very was we were what when where which while who whom
    why will with would you your yours yourself yourselves
    """.split()
)

NEGATIONS = frozenset(
    {"not", "no", "never", "none", "cannot", "cant", "can't", "dont", "don't", "without", "neither", "nor"}
)

_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without punctuation."""
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text or "")]


def content_tokens(text: str) -> list[str]:
    """Tokens with common stopwords removed."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def strip_citations(text: str) -> str:
    """Remove bracketed citation markers and collapse whitespace."""
    cleaned = _WS_RE.sub(" ", CITATION_RE.sub(" ", text or "")).strip()
    return re.sub(r"\s+([.,!?;:])", r"\1", cleaned)


def extract_citations(text: str) -> list[str]:
    """Return unique citation IDs in first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for match in CITATION_RE.finditer(text or ""):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


_ABBREVIATIONS = frozenset(
    """
    mr mrs ms dr prof sr jr st vs etc cf ca approx dept univ inc ltd co corp
    no vol fig al ed eds gen gov sen rep capt col lt sgt rev hon pres mt ft
    ave blvd rd est min max avg pop dist jan feb mar apr jun jul aug sep sept
    oct nov dec ph.d
    """.split()
)


def _ends_with_abbreviation(sentence: str) -> bool:
    s = sentence.strip()
    if not s.endswith("."):
        return False
    if re.search(r"(?:\b[A-Za-z]\.){2,}$", s):
        return True
    match = re.search(r"([A-Za-z]+)\.$", s)
    if not match:
        return False
    token = match.group(1)
    if len(token) == 1 and token.isupper():
        return True
    return token.lower() in _ABBREVIATIONS


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Split text into sentence spans.

    A sentence ends at '.', '?' or '!' followed by whitespace or end of text.
    Common abbreviations and single-letter initials do not end a sentence, so
    names like "J. K. Rowling" and titles like "Dr. Smith" stay intact. The
    splitter remains a deterministic heuristic; use an LLM decomposer for final
    publication runs and report decomposition quality.
    """
    text = text or ""
    if not text.strip():
        return []
    pattern = re.compile(r".*?[.!?](?=\s|$)|.+$", re.DOTALL)
    spans: list[tuple[str, int, int]] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        raw = match.group(0)
        left = len(raw) - len(raw.lstrip())
        right = len(raw) - len(raw.rstrip())
        start += left
        end -= right
        if end > start:
            spans.append((text[start:end], start, end))
    # Attach trailing citation-only fragments (e.g. "Sentence. [d1].") to the
    # preceding sentence so that citations stay with the claim they support.
    merged: list[tuple[str, int, int]] = []
    for sentence, start, end in spans:
        residue = strip_citations(sentence)
        if merged and not re.search(r"[A-Za-z0-9]", residue):
            _, prev_start, _ = merged[-1]
            raw = text[prev_start:end]
            left = len(raw) - len(raw.lstrip())
            right = len(raw) - len(raw.rstrip())
            ns, ne = prev_start + left, end - right
            merged[-1] = (text[ns:ne], ns, ne)
        elif merged and _ends_with_abbreviation(strip_citations(merged[-1][0])):
            _, prev_start, _ = merged[-1]
            raw = text[prev_start:end]
            left = len(raw) - len(raw.lstrip())
            right = len(raw) - len(raw.rstrip())
            ns, ne = prev_start + left, end - right
            merged[-1] = (text[ns:ne], ns, ne)
        else:
            merged.append((sentence, start, end))
    return merged


def normalize_answer(text: str) -> str:
    """Normalize an answer for exact/containment QA scoring."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _ARTICLES_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def normalized_claim(text: str) -> str:
    """Normalize claim text for equality checks and cache keys."""
    text = strip_citations(text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def slugify(value: str, max_len: int = 48) -> str:
    """Make a stable, citation-safe identifier."""
    value = unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (value[:max_len] or "doc")


def find_span(text: str, needle: str, start_at: int = 0) -> tuple[int, int]:
    """Find a substring span with a whitespace-tolerant fallback."""
    idx = text.find(needle, start_at)
    if idx >= 0:
        return idx, idx + len(needle)
    parts = needle.split()
    if not parts:
        return start_at, start_at
    pattern = r"\s+".join(re.escape(p) for p in parts)
    match = re.search(pattern, text[start_at:])
    if match:
        return start_at + match.start(), start_at + match.end()
    return start_at, start_at
