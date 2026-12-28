"""Claim-passage verification backends."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Any

from .text import content_tokens, split_sentences, tokenize
from .types import EvidenceScore

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


class Verifier(ABC):
    @abstractmethod
    def score(self, claim: str, passage: str) -> EvidenceScore:
        raise NotImplementedError

    @abstractmethod
    def describe(self) -> str:
        raise NotImplementedError


class LexicalVerifier(Verifier):
    """Offline lexical support/contradiction heuristic for smoke checks.

    It uses content-word recall plus simple number and negation conflict rules.
    It is a deterministic stand-in for an NLI model, not a scientific verifier.
    """

    def describe(self) -> str:
        return "lexical:v1"

    def score(self, claim: str, passage: str) -> EvidenceScore:
        c_tokens = content_tokens(claim)
        p_tokens = content_tokens(passage)
        c_set, p_set = set(c_tokens), set(p_tokens)
        overlap = len(c_set & p_set) / max(1, len(c_set))
        negation_words = {"not", "no", "never", "none", "cannot", "cant", "can't", "dont", "don't", "without", "neither", "nor"}
        c_neg = {t for t in tokenize(claim) if t in negation_words}
        p_neg = {t for t in tokenize(passage) if t in negation_words}
        c_nums = set(_NUMBER_RE.findall(claim))
        p_nums = set(_NUMBER_RE.findall(passage))
        neg_conflict = bool(c_neg) != bool(p_neg)
        num_conflict = bool(c_nums) and not c_nums.issubset(p_nums)
        conflict = neg_conflict or num_conflict

        if overlap >= 0.75 and not conflict:
            support = 0.55 + 0.35 * overlap
            refute = 0.05
        elif overlap >= 0.40 and conflict:
            support = 0.05
            refute = min(0.95, 0.70 + 0.20 * overlap)
        elif overlap >= 0.40:
            support = 0.35 * overlap
            refute = 0.05
        else:
            support = 0.10 * overlap
            refute = 0.05
        neutral = max(0.0, 1.0 - support - refute)
        total = support + refute + neutral
        return EvidenceScore(support=support / total, refute=refute / total, neutral=neutral / total)


class NLIVerifier(Verifier):
    """NLI cross-encoder verifier (requires `transformers` and `torch`)."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small") -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "NLI verification needs torch and transformers: pip install -e '.[hf]'"
            ) from exc
        self._torch = torch
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self._id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}

    def describe(self) -> str:
        return f"nli:{self.model_name}"

    def _map_probs(self, probs: list[float]) -> EvidenceScore:
        out = {"support": 0.0, "refute": 0.0, "neutral": 0.0}
        for idx, prob in enumerate(probs):
            label = self._id2label.get(idx, str(idx))
            if "contradict" in label or label == "refute":
                out["refute"] += float(prob)
            elif "entail" in label or "support" in label:
                out["support"] += float(prob)
            else:
                out["neutral"] += float(prob)
        total = sum(out.values()) or 1.0
        return EvidenceScore(
            support=out["support"] / total,
            refute=out["refute"] / total,
            neutral=out["neutral"] / total,
        )

    def score(self, claim: str, passage: str) -> EvidenceScore:
        torch = self._torch
        # Cross-encoder NLI models expect (premise, hypothesis), not
        # (hypothesis, premise). Passing claim first makes even verbatim
        # supporting facts look neutral.
        sentences = [sentence for sentence, _start, _end in split_sentences(passage)] or [passage]
        # Score each sentence as the premise. A passage can contain both a
        # sentence that supports the claim and an unrelated sentence that
        # contradicts it; prefer the clearest supporting sentence so that an
        # unrelated refutation does not veto real support.
        inputs = self.tokenizer(
            sentences,
            [claim] * len(sentences),
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).tolist()
        scores = [self._map_probs(row) for row in probs]
        if not scores:
            return EvidenceScore(support=0.0, refute=0.0, neutral=1.0)
        best_support = max(scores, key=lambda score: score.support)
        if best_support.support >= 0.5:
            return best_support
        return max(scores, key=lambda score: max(score.support, score.refute))


class CachedVerifier(Verifier):
    """In-memory score cache keyed by claim and passage text."""

    def __init__(self, inner: Verifier) -> None:
        self.inner = inner
        self._cache: dict[str, list[float]] = {}
        self.hits = 0
        self.misses = 0

    def describe(self) -> str:
        return self.inner.describe()

    def score(self, claim: str, passage: str) -> EvidenceScore:
        key = hashlib.sha256(f"{claim}\x00{passage}".encode("utf-8")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return EvidenceScore(*cached)
        self.misses += 1
        result = self.inner.score(claim, passage)
        self._cache[key] = [result.support, result.refute, result.neutral]
        return result


def make_verifier(backend: str, nli_model: str = "cross-encoder/nli-deberta-v3-small") -> Verifier:
    if backend == "lexical":
        return CachedVerifier(LexicalVerifier())
    if backend == "nli":
        return CachedVerifier(NLIVerifier(nli_model))
    raise ValueError(f"Unknown verifier backend: {backend}")
