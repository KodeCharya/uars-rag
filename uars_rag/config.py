"""Experiment configuration and validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RunSettings:
    run_name: str = "experiment"
    seed: int = 13
    output_dir: str = "results"
    log_dir: str = "logs"
    cache_dir: str = ".cache/uars_rag"
    cache_enabled: bool = True


@dataclass
class DataSettings:
    corpus_path: str = "data/smoke/corpus.jsonl"
    examples_path: str = "data/smoke/examples.jsonl"
    max_examples: int = 0
    sample_seed: int | None = None


@dataclass
class RetrievalSettings:
    naive_backend: str = "dense"  # dense | bm25 | hybrid
    initial_k: int = 10
    claim_k: int = 5
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    embedder: str = "hashing"  # hashing | sentence_transformer
    embedding_dim: int = 256
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker: str = "lexical"  # lexical | cross_encoder
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60
    hybrid_candidates: int = 20


@dataclass
class GenerationSettings:
    backend: str = "extractive"  # extractive | hf | llama_cpp | openai_compatible
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    max_new_tokens: int = 512
    temperature: float = 0.0
    load_in_4bit: bool = False
    api_base_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    request_timeout_s: int = 120


@dataclass
class ClaimSettings:
    backend: str = "sentence"  # sentence | llm
    max_new_tokens: int = 512


@dataclass
class VerificationSettings:
    backend: str = "lexical"  # lexical | nli
    nli_model: str = "cross-encoder/nli-deberta-v3-small"


@dataclass
class UncertaintySettings:
    # [intercept, U_model, U_evidence, U_retrieval, U_consistency]
    weights: list[float] = field(default_factory=lambda: [-0.5, 0.0, 1.4, 0.4, 1.0])
    tau_U: float = 0.6
    tau_S: float = 0.7
    tau_K: float = 0.5
    tau_P: float = 0.15
    alpha: float = 1.0
    evidence_per_claim: int = 3
    tau_abstain: float = 0.25
    confidence_aggregation: str = "min"  # min | mean


@dataclass
class ControllerSettings:
    max_rounds: int = 2
    max_retrieval_calls: int = 3  # total, includes the initial retrieval call
    max_llm_calls: int = 10
    token_budget: int = 0  # 0 means no token budget
    max_tries_per_claim: int = 2
    min_risk_reduction: float = 0.02
    min_benefit_per_cost: float = 0.0
    no_progress_patience: int = 1
    monotone_acceptance: bool = True
    enable_abstention: bool = True


@dataclass
class EvaluationSettings:
    decomposer: str = "sentence"  # sentence | llm
    verifier: str = "lexical"  # lexical | nli
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    support_threshold: float = 0.55
    contradiction_threshold: float = 0.5
    n_bootstrap: int = 1000
    bootstrap_seed: int = 13
    bootstrap_confidence: float = 0.95
    run_comparisons: bool = True
    comparison_metrics: list[str] = field(
        default_factory=lambda: [
            "correct",
            "answer_f1",
            "answer_group_recall",
            "claim_support_gold",
            "claim_support_retrieved",
            "faithful_gold",
            "faithful_retrieved",
            "citation_precision",
            "citation_recall",
            "cost",
            "retrieval_calls",
            "edit_calls",
            "llm_calls",
        ]
    )


@dataclass
class CostSettings:
    retrieval_call: float = 1.0
    tokens_per_1k: float = 0.2
    latency_per_second: float = 0.05

    def cost(self, retrieval_calls: int, total_tokens: int, latency_ms: float) -> float:
        return (
            self.retrieval_call * retrieval_calls
            + self.tokens_per_1k * (total_tokens / 1000.0)
            + self.latency_per_second * (latency_ms / 1000.0)
        )


@dataclass
class ExperimentConfig:
    run: RunSettings = field(default_factory=RunSettings)
    data: DataSettings = field(default_factory=DataSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    generation: GenerationSettings = field(default_factory=GenerationSettings)
    claims: ClaimSettings = field(default_factory=ClaimSettings)
    verification: VerificationSettings = field(default_factory=VerificationSettings)
    uncertainty: UncertaintySettings = field(default_factory=UncertaintySettings)
    controller: ControllerSettings = field(default_factory=ControllerSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    cost: CostSettings = field(default_factory=CostSettings)
    systems: list[str] = field(
        default_factory=lambda: [
            "naive_rag",
            "hybrid_rag",
            "verification_rag",
            "uncertainty_rag",
            "adaptive_rag",
            "uars_rag",
        ]
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_SECTION_TYPES = {
    "run": RunSettings,
    "data": DataSettings,
    "retrieval": RetrievalSettings,
    "generation": GenerationSettings,
    "claims": ClaimSettings,
    "verification": VerificationSettings,
    "uncertainty": UncertaintySettings,
    "controller": ControllerSettings,
    "evaluation": EvaluationSettings,
    "cost": CostSettings,
}


def _build_section(name: str, cls: type, raw: Any) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid keys or values in config section '{name}': {exc}") from exc


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")
    unknown = set(raw) - set(_SECTION_TYPES) - {"systems"}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, cls in _SECTION_TYPES.items():
        kwargs[name] = _build_section(name, cls, raw.get(name))
    if "systems" in raw:
        systems = raw["systems"]
        if not isinstance(systems, list) or not all(isinstance(s, str) for s in systems):
            raise ValueError("'systems' must be a list of system names.")
        kwargs["systems"] = list(systems)
    cfg = ExperimentConfig(**kwargs)
    validate_config(cfg)
    return cfg


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return config_from_dict(raw)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)


def validate_config(config: ExperimentConfig) -> None:
    r = config.retrieval
    if r.naive_backend not in {"dense", "bm25", "hybrid"}:
        raise ValueError("retrieval.naive_backend must be dense, bm25, or hybrid.")
    if r.embedder not in {"hashing", "sentence_transformer"}:
        raise ValueError("retrieval.embedder must be hashing or sentence_transformer.")
    if r.reranker not in {"lexical", "cross_encoder"}:
        raise ValueError("retrieval.reranker must be lexical or cross_encoder.")
    if r.initial_k <= 0 or r.claim_k <= 0:
        raise ValueError("retrieval.initial_k and retrieval.claim_k must be positive.")

    g = config.generation
    if g.backend not in {"extractive", "hf", "llama_cpp", "openai_compatible"}:
        raise ValueError("generation.backend must be extractive, hf, llama_cpp, or openai_compatible.")
    if g.temperature < 0:
        raise ValueError("generation.temperature must be non-negative.")

    if config.claims.backend not in {"sentence", "llm"}:
        raise ValueError("claims.backend must be sentence or llm.")
    if config.verification.backend not in {"lexical", "nli"}:
        raise ValueError("verification.backend must be lexical or nli.")

    u = config.uncertainty
    if len(u.weights) != 5:
        raise ValueError("uncertainty.weights must have 5 values: intercept + 4 signals.")
    for name in ("tau_U", "tau_S", "tau_K", "tau_P", "tau_abstain"):
        if not 0.0 <= getattr(u, name) <= 1.0:
            raise ValueError(f"uncertainty.{name} must be in [0, 1].")
    if u.evidence_per_claim <= 0:
        raise ValueError("uncertainty.evidence_per_claim must be positive.")
    if u.confidence_aggregation not in {"min", "mean"}:
        raise ValueError("uncertainty.confidence_aggregation must be min or mean.")

    c = config.controller
    if c.max_rounds < 0 or c.max_retrieval_calls < 1 or c.max_llm_calls < 1:
        raise ValueError("Controller round, retrieval, and LLM limits are invalid.")
    if c.max_tries_per_claim < 1 or c.no_progress_patience < 1:
        raise ValueError("Controller retry and patience limits must be positive.")
    if c.token_budget < 0 or c.min_risk_reduction < 0 or c.min_benefit_per_cost < 0:
        raise ValueError("Controller budget and benefit thresholds must be non-negative.")

    e = config.evaluation
    if e.decomposer not in {"sentence", "llm"}:
        raise ValueError("evaluation.decomposer must be sentence or llm.")
    if e.verifier not in {"lexical", "nli"}:
        raise ValueError("evaluation.verifier must be lexical or nli.")
    if not 0.0 <= e.support_threshold <= 1.0 or not 0.0 <= e.contradiction_threshold <= 1.0:
        raise ValueError("Evaluation thresholds must be in [0, 1].")
    if e.n_bootstrap < 0:
        raise ValueError("evaluation.n_bootstrap must be non-negative.")
    if not 0.5 < e.bootstrap_confidence < 1.0:
        raise ValueError("evaluation.bootstrap_confidence must be in (0.5, 1).")

    known_systems = {
        "naive_rag",
        "hybrid_rag",
        "verification_rag",
        "uncertainty_rag",
        "adaptive_rag",
        "uars_rag",
    }
    unknown_systems = [s for s in config.systems if s not in known_systems]
    if unknown_systems:
        raise ValueError(f"Unknown systems: {unknown_systems}. Known: {sorted(known_systems)}")
    if len(set(config.systems)) != len(config.systems):
        raise ValueError("'systems' contains duplicates.")
