"""Atomic claim decomposition backends."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from .generation import Generator
from .text import content_tokens, extract_citations, find_span, split_sentences, strip_citations
from .types import Claim, ClaimDecomposition


class ClaimDecomposer(ABC):
    @abstractmethod
    def decompose(self, answer: str) -> ClaimDecomposition:
        raise NotImplementedError

    @abstractmethod
    def describe(self) -> str:
        raise NotImplementedError


class SentenceClaimDecomposer(ClaimDecomposer):
    """One claim per sentence; citations are parsed and kept as metadata.

    This is a deterministic fallback. A sentence can contain several atomic
    facts, so report decomposition quality if this backend is used in a paper.
    """

    def decompose(self, answer: str) -> ClaimDecomposition:
        claims: list[Claim] = []
        start_at = 0
        for sentence, start, end in _spans(answer):
            cited = extract_citations(sentence)
            text = strip_citations(sentence)
            if not text:
                start_at = end
                continue
            claims.append(
                Claim(
                    id=f"c{len(claims) + 1}",
                    text=text,
                    start=start,
                    end=end,
                    cited_ids=cited,
                )
            )
            start_at = end
        return ClaimDecomposition(claims=claims)

    def describe(self) -> str:
        return "sentence"


def _spans(answer: str) -> list[tuple[str, int, int]]:
    from .text import split_sentences

    return split_sentences(answer)


class LLMClaimDecomposer(ClaimDecomposer):
    """Prompted JSON decomposition with a sentence-level fallback."""

    def __init__(self, generator: Generator, max_new_tokens: int = 512) -> None:
        self.generator = generator
        self.max_new_tokens = max_new_tokens
        self.fallback = SentenceClaimDecomposer()

    def describe(self) -> str:
        return f"llm:{self.generator.describe()}"

    def decompose(self, answer: str) -> ClaimDecomposition:
        prompt = (
            "Split the answer into atomic factual claims. Return ONLY a JSON array. "
            "Each element must be an object with keys 'text' (one self-contained claim, "
            "without citations) and 'cited_ids' (a JSON list of the exact evidence id "
            "strings cited for that claim, without square brackets). Keep the original "
            "claim order. Do not add facts.\n\n"
            f"Answer:\n{answer}"
        )
        result = self.generator.complete(prompt, max_new_tokens=self.max_new_tokens)
        claims = self._parse(result.text, answer)
        if claims is None:
            fallback = self.fallback.decompose(answer)
            claims = fallback.claims
        return ClaimDecomposition(
            claims=claims,
            llm_calls=result.llm_calls,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=result.latency_ms,
        )

    def _parse(self, raw: str, answer: str) -> list[Claim] | None:
        left, right = raw.find("["), raw.rfind("]")
        if left < 0 or right <= left:
            return None
        try:
            data = json.loads(raw[left : right + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(data, list):
            return None
        claims: list[Claim] = []
        cursor = 0
        sentences = split_sentences(answer)
        for item in data:
            if not isinstance(item, dict):
                continue
            text = strip_citations(str(item.get("text", ""))).strip()
            if not text:
                continue
            raw_cited = item.get("cited_ids") or []
            if isinstance(raw_cited, str):
                raw_cited = [raw_cited]
            cited: list[str] = []
            if isinstance(raw_cited, list):
                for entry in raw_cited:
                    value = str(entry).strip()
                    if not value:
                        continue
                    found = extract_citations(value)
                    if found:
                        ids = found
                    else:
                        cleaned = value.strip("[]() \t")
                        ids = [cleaned] if cleaned and re.fullmatch(r"[A-Za-z0-9_.:-]+", cleaned) else []
                    for cid in ids:
                        if cid not in cited:
                            cited.append(cid)
            if not cited:
                cited = extract_citations(str(item.get("text", "")))
            start, end = find_span(answer, text, cursor)
            matched_sentence: str | None = None
            if end == start:
                matched = _match_sentence(sentences, text, cursor)
                if matched is not None:
                    start, end, matched_sentence = matched
            if end == start:
                start, end = 0, 0
            else:
                cursor = end
            if not cited:
                if matched_sentence is None and end > start:
                    for sentence, s_start, s_end in sentences:
                        if s_start <= start < s_end:
                            matched_sentence = sentence
                            break
                if matched_sentence:
                    cited = extract_citations(matched_sentence)
            claims.append(
                Claim(
                    id=f"c{len(claims) + 1}",
                    text=text,
                    start=start,
                    end=end,
                    cited_ids=cited,
                )
            )
        return claims or None


def _match_sentence(
    sentences: list[tuple[str, int, int]], text: str, cursor: int
) -> tuple[int, int, str] | None:
    """Find the best source sentence for a claim whose text omits citations."""
    claim_tokens = set(content_tokens(text))
    if not claim_tokens:
        return None
    best: tuple[tuple[int, float, int, int], int, int, str] | None = None
    needle = text.strip().lower()
    for sentence, s_start, s_end in sentences:
        if s_start < cursor:
            continue
        body = strip_citations(sentence)
        body_tokens = set(content_tokens(body))
        overlap = len(claim_tokens & body_tokens) / len(claim_tokens)
        exact = bool(needle) and needle in body.lower()
        if not exact and overlap < 0.5:
            continue
        key = (
            1 if exact else 0,
            overlap,
            1 if s_start >= cursor else 0,
            -abs(s_start - cursor),
        )
        if best is None or key > best[0]:
            best = (key, s_start, s_end, sentence)
    if best is None:
        return None
    return best[1], best[2], best[3]


def make_decomposer(backend: str, generator: Generator | None = None, max_new_tokens: int = 512) -> ClaimDecomposer:
    if backend == "sentence":
        return SentenceClaimDecomposer()
    if backend == "llm":
        if generator is None:
            raise ValueError("LLM claim decomposition needs a generator.")
        return LLMClaimDecomposer(generator, max_new_tokens=max_new_tokens)
    raise ValueError(f"Unknown claim decomposition backend: {backend}")
