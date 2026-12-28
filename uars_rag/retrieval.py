"""Retrievers and rerankers.

`hashing` and `lexical` are deterministic offline components used for smoke
checks of the harness. They are not semantic models and must not be presented
as strong baselines. Use `sentence_transformer` and `cross_encoder` for real
experiments (optional dependencies).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter, OrderedDict
from typing import Protocol, Sequence

import numpy as np

from .config import RetrievalSettings
from .text import content_tokens
from .types import Passage, RetrievalResult


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...
    def describe(self) -> str: ...


class HashingEmbedder:
    """Signed feature hashing over unigrams and bigrams (offline fallback)."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def describe(self) -> str:
        return f"hashing:dim={self.dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = content_tokens(text)
            features: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
            features += [(f"{a} {b}", 0.5) for a, b in zip(tokens, tokens[1:])]
            for feature, weight in features:
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                matrix[row, idx] += sign * weight
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix


class SentenceTransformerEmbedder:
    """Dense embedder backed by sentence-transformers (lazy import)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Dense retrieval needs sentence-transformers. Install with: "
                "pip install -e '.[dense]'"
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def describe(self) -> str:
        return f"sentence_transformer:{self.model_name}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class BM25Retriever:
    def __init__(
        self,
        passages: Sequence[Passage],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self.name = "bm25"
        self._tokens: list[list[str]] = [content_tokens(p.text + " " + p.title) for p in self.passages]
        self._lengths = [len(t) for t in self._tokens]
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._df: Counter[str] = Counter()
        self._tf: list[Counter[str]] = []
        for tokens in self._tokens:
            counts = Counter(tokens)
            self._tf.append(counts)
            for term in counts:
                self._df[term] += 1
        self._n = len(self.passages)

    @property
    def size(self) -> int:
        return self._n

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def retrieve(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        q_terms = content_tokens(query)
        scored: list[tuple[float, int]] = []
        for idx, counts in enumerate(self._tf):
            if not counts:
                continue
            length = self._lengths[idx]
            norm = 1.0 - self.b + self.b * (length / self._avg_len if self._avg_len else 1.0)
            score = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self._idf(term) * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda item: (-item[0], self.passages[item[1]].id))
        chosen = scored[: max(0, k)]
        return RetrievalResult(
            query=query,
            passages=[self.passages[idx] for _, idx in chosen],
            scores=[float(score) for score, _ in chosen],
            calls=1,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            metadata={"retriever": "bm25"},
        )


class DenseRetriever:
    def __init__(self, passages: Sequence[Passage], embedder: Embedder) -> None:
        self.passages = list(passages)
        self.embedder = embedder
        self.name = "dense"
        self._texts = [p.text + " " + p.title for p in self.passages]
        self._matrix = (
            embedder.embed(self._texts) if self._texts else np.zeros((0, 0), dtype=np.float32)
        )

    @property
    def size(self) -> int:
        return len(self.passages)

    def retrieve(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        if not self.passages or k <= 0:
            return RetrievalResult(query=query, passages=[], scores=[], calls=1, metadata={"retriever": "dense"})
        q_vec = self.embedder.embed([query])[0]
        sims = self._matrix @ q_vec
        order = sorted(range(len(self.passages)), key=lambda i: (-float(sims[i]), self.passages[i].id))
        chosen = [(float(sims[i]), i) for i in order[:k] if float(sims[i]) > 0.0]
        return RetrievalResult(
            query=query,
            passages=[self.passages[i] for _, i in chosen],
            scores=[score for score, _ in chosen],
            calls=1,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            metadata={"retriever": "dense", "embedder": self.embedder.describe()},
        )


class LexicalReranker:
    """Deterministic query-overlap reranker for offline smoke checks."""

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Passage, float]],
        top_k: int,
    ) -> list[tuple[Passage, float]]:
        q = set(content_tokens(query))
        scored: list[tuple[float, float, Passage]] = []
        for passage, base in candidates:
            d = set(content_tokens(passage.text + " " + passage.title))
            overlap = len(q & d) / max(1, len(q))
            scored.append((overlap, base, passage))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        return [(passage, float(overlap)) for overlap, _, passage in scored[: max(0, top_k)]]


class CrossEncoderReranker:
    """Cross-encoder reranker backed by sentence-transformers (lazy import)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Cross-encoder reranking needs sentence-transformers. Install with: "
                "pip install -e '.[dense]'"
            ) from exc
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Passage, float]],
        top_k: int,
    ) -> list[tuple[Passage, float]]:
        if not candidates:
            return []
        pairs = [[query, p.text] for p, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (-float(item[1]), item[0][0].id),
        )
        return [(p, float(score)) for (p, _), score in ranked[: max(0, top_k)]]


class HybridRetriever:
    """BM25 + dense retrieval with reciprocal-rank fusion, then reranking."""

    def __init__(
        self,
        passages: Sequence[Passage],
        bm25: BM25Retriever,
        dense: DenseRetriever,
        reranker: LexicalReranker | CrossEncoderReranker,
        rrf_k: int = 60,
        candidate_k: int = 20,
    ) -> None:
        self.passages = list(passages)
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.name = "hybrid"

    @property
    def size(self) -> int:
        return len(self.passages)

    def retrieve(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        fetch_k = max(self.candidate_k, k, 1)
        bm25_res = self.bm25.retrieve(query, fetch_k)
        dense_res = self.dense.retrieve(query, fetch_k)
        fused: "OrderedDict[str, tuple[Passage, float]]" = OrderedDict()
        for result in (bm25_res, dense_res):
            for rank, (passage, _score) in enumerate(zip(result.passages, result.scores), 1):
                prev = fused.get(passage.id)
                increment = 1.0 / (self.rrf_k + rank)
                if prev is None:
                    fused[passage.id] = (passage, increment)
                else:
                    fused[passage.id] = (prev[0], prev[1] + increment)
        candidates = sorted(fused.values(), key=lambda item: (-item[1], item[0].id))
        if not candidates:
            return RetrievalResult(
                query=query,
                passages=[],
                scores=[],
                calls=1,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                metadata={"retriever": "hybrid", "bm25_hits": 0, "dense_hits": 0},
            )
        reranked = self.reranker.rerank(query, candidates, k)
        return RetrievalResult(
            query=query,
            passages=[p for p, _ in reranked],
            scores=[score for _, score in reranked],
            calls=1,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            metadata={
                "retriever": "hybrid",
                "bm25_hits": len(bm25_res.passages),
                "dense_hits": len(dense_res.passages),
                "fused_candidates": len(candidates),
            },
        )


def make_bm25(settings: RetrievalSettings, passages: Sequence[Passage]) -> BM25Retriever:
    return BM25Retriever(passages, k1=settings.bm25_k1, b=settings.bm25_b)


def make_dense(settings: RetrievalSettings, passages: Sequence[Passage]) -> DenseRetriever:
    if settings.embedder == "hashing":
        embedder: Embedder = HashingEmbedder(settings.embedding_dim)
    elif settings.embedder == "sentence_transformer":
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
    else:
        raise ValueError(f"Unknown embedder: {settings.embedder}")
    return DenseRetriever(passages, embedder)


def make_reranker(settings: RetrievalSettings) -> LexicalReranker | CrossEncoderReranker:
    if settings.reranker == "lexical":
        return LexicalReranker()
    if settings.reranker == "cross_encoder":
        return CrossEncoderReranker(settings.reranker_model)
    raise ValueError(f"Unknown reranker: {settings.reranker}")


def build_retrievers(
    settings: RetrievalSettings,
    passages: Sequence[Passage],
) -> dict[str, BM25Retriever | DenseRetriever | HybridRetriever]:
    bm25 = make_bm25(settings, passages)
    dense = make_dense(settings, passages)
    hybrid = HybridRetriever(
        passages,
        bm25=bm25,
        dense=dense,
        reranker=make_reranker(settings),
        rrf_k=settings.rrf_k,
        candidate_k=settings.hybrid_candidates,
    )
    return {"bm25": bm25, "dense": dense, "hybrid": hybrid}
