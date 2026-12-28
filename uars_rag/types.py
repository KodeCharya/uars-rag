"""Shared data types for the UARS-RAG experiment harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetExample:
    id: str
    question: str
    dataset: str = "unknown"
    answers: list[str] = field(default_factory=list)
    gold_passages: list[str] = field(default_factory=list)
    gold_label: str | None = None
    task_type: str = "qa"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Claim:
    id: str
    text: str
    start: int = 0
    end: int = 0
    cited_ids: list[str] = field(default_factory=list)
    factual: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimRecord:
    id: str
    text: str
    start: int = 0
    end: int = 0
    cited_ids: list[str] = field(default_factory=list)
    confidence: float | None = None
    # [U_model, U_evidence, U_retrieval, U_consistency] when uncertainty is used.
    signals: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceScore:
    support: float
    refute: float
    neutral: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class RetrievalResult:
    query: str
    passages: list[Passage]
    scores: list[float]
    calls: int = 1
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "passage_ids": [p.id for p in self.passages],
            "scores": [float(s) for s in self.scores],
            "calls": self.calls,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }


@dataclass
class GenerationResult:
    text: str
    llm_calls: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    mean_logprob: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimDecomposition:
    claims: list[Claim]
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class SystemOutput:
    system: str
    example_id: str
    answer: str
    initial_retrieved_ids: list[str] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    retrieval_calls: int = 0
    edit_calls: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    rounds: int = 0
    abstained: bool = False
    confidence: float | None = None
    claims: list[ClaimRecord] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
