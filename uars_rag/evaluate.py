"""Independent output evaluation and aggregate metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .claims import ClaimDecomposer
from .config import CostSettings, EvaluationSettings
from .metrics import (
    answer_group_recall,
    best_token_f1,
    calibration_metrics,
    is_correct_answer,
    safe_mean,
)
from .text import normalize_answer
from .types import ClaimRecord, DatasetExample, Passage, SystemOutput
from .verification import Verifier

_ABSTAIN_GOLD = {
    "insufficient information",
    "not enough information",
    "unanswerable",
    "cannot be determined",
    "unknown",
    "no answer",
}


@dataclass
class ClaimEvaluation:
    claim_id: str
    text: str
    cited_ids: list[str] = field(default_factory=list)
    confidence: float | None = None
    signals: list[float] | None = None
    max_support_retrieved: float | None = None
    max_refute_retrieved: float | None = None
    supported_retrieved: bool | None = None
    max_support_gold: float | None = None
    max_refute_gold: float | None = None
    supported_gold: bool | None = None
    citation_correct: int = 0
    citation_total: int = 0

    def support_for_calibration(self) -> float | None:
        if self.supported_gold is not None:
            return 1.0 if self.supported_gold else 0.0
        if self.supported_retrieved is not None:
            return 1.0 if self.supported_retrieved else 0.0
        return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExampleEvaluation:
    system: str
    example_id: str
    dataset: str
    correct: bool
    answer_f1: float
    answer_group_recall: float | None
    abstained: bool
    error: str | None
    cost: float
    retrieval_calls: int
    edit_calls: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    rounds: int
    confidence: float | None
    n_claims: int
    n_supported_retrieved: int
    n_supported_gold: int
    n_gold_assessed: int
    faithful_retrieved: bool | None
    faithful_gold: bool | None
    n_cites: int
    n_correct_cites: int
    n_claims_with_correct_cite: int
    citation_precision: float | None
    citation_recall: float | None
    retrieval_recall_initial: float | None
    retrieval_recall_final: float | None
    claims: list[ClaimEvaluation] = field(default_factory=list)

    def to_record(self) -> dict[str, Any]:
        n = self.n_claims
        return {
            "system": self.system,
            "example_id": self.example_id,
            "dataset": self.dataset,
            "correct": int(self.correct),
            "answer_f1": self.answer_f1,
            "answer_group_recall": self.answer_group_recall,
            "abstained": int(self.abstained),
            "error": int(self.error is not None),
            "cost": self.cost,
            "retrieval_calls": self.retrieval_calls,
            "edit_calls": self.edit_calls,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "rounds": self.rounds,
            "confidence": self.confidence,
            "n_claims": n,
            "claim_support_retrieved": (self.n_supported_retrieved / n) if n else None,
            "claim_support_gold": (self.n_supported_gold / self.n_gold_assessed) if self.n_gold_assessed else None,
            "faithful_retrieved": _optional_bool(self.faithful_retrieved),
            "faithful_gold": _optional_bool(self.faithful_gold),
            "citation_precision": self.citation_precision,
            "citation_recall": self.citation_recall,
            "retrieval_recall_initial": self.retrieval_recall_initial,
            "retrieval_recall_final": self.retrieval_recall_final,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["claims"] = [c.to_dict() for c in self.claims]
        return data


def _optional_bool(value: bool | None) -> int | None:
    return None if value is None else int(value)


def _support_against(
    claim_text: str,
    passages: Sequence[Passage],
    verifier: Verifier,
    support_threshold: float,
    contradiction_threshold: float,
) -> tuple[float | None, float | None, bool | None]:
    if not passages:
        return None, None, None
    judgments = [verifier.score(claim_text, passage.text) for passage in passages]
    max_support = max(judgment.support for judgment in judgments)
    max_refute = max(judgment.refute for judgment in judgments)
    # A passage supports a claim only when its own support clears the threshold
    # and its own contradiction stays below the limit. Taking max support and
    # max refute across different passages lets one unrelated contradiction
    # veto a clear supporting passage.
    supported = any(
        judgment.support >= support_threshold and judgment.refute < contradiction_threshold
        for judgment in judgments
    )
    return max_support, max_refute, supported


def evaluate_output(
    output: SystemOutput,
    example: DatasetExample,
    corpus_by_id: dict[str, Passage],
    verifier: Verifier,
    decomposer: ClaimDecomposer,
    settings: EvaluationSettings,
    cost_settings: CostSettings,
) -> ExampleEvaluation:
    """Evaluate one system output independently of the system's own decisions."""
    records: list[ClaimRecord] = list(output.claims)
    if output.error is None and not records and not output.abstained:
        decomposition = decomposer.decompose(output.answer)
        records = [
            ClaimRecord(
                id=c.id, text=c.text, start=c.start, end=c.end, cited_ids=list(c.cited_ids), confidence=None
            )
            for c in decomposition.claims
        ]

    abstained = bool(output.abstained)
    if abstained:
        correct = any(normalize_answer(a) in _ABSTAIN_GOLD for a in example.answers)
        answer_f1 = 0.0
    else:
        correct = bool(output.error is None and is_correct_answer(output.answer, example.answers))
        answer_f1 = best_token_f1(output.answer, example.answers) if output.error is None else 0.0

    raw_groups = example.metadata.get("answer_groups")
    groups: list[list[str]] = []
    if isinstance(raw_groups, list):
        for group in raw_groups:
            if isinstance(group, (list, tuple)):
                cleaned = [str(a) for a in group if str(a).strip()]
                if cleaned:
                    groups.append(cleaned)
    if groups:
        if abstained or output.error is not None:
            group_recall: float | None = 0.0
        else:
            group_recall = answer_group_recall(output.answer, groups)
    else:
        group_recall = None

    retrieved = [corpus_by_id[pid] for pid in output.retrieved_ids if pid in corpus_by_id]
    gold = [corpus_by_id[pid] for pid in example.gold_passages if pid in corpus_by_id]
    gold_available = bool(gold)

    claim_evals: list[ClaimEvaluation] = []
    for record in records:
        max_sup_r, max_ref_r, supported_r = _support_against(
            record.text, retrieved, verifier, settings.support_threshold, settings.contradiction_threshold
        )
        if supported_r is None:
            supported_r = False
        max_sup_g: float | None = None
        max_ref_g: float | None = None
        supported_g: bool | None = None
        if gold_available:
            max_sup_g, max_ref_g, supported_g = _support_against(
                record.text, gold, verifier, settings.support_threshold, settings.contradiction_threshold
            )
            if supported_g is None:
                supported_g = False

        correct_citations = 0
        for cid in record.cited_ids:
            passage = corpus_by_id.get(cid)
            if passage is None:
                continue
            score = verifier.score(record.text, passage.text)
            if score.support >= settings.support_threshold and score.refute < settings.contradiction_threshold:
                correct_citations += 1
        claim_evals.append(
            ClaimEvaluation(
                claim_id=record.id,
                text=record.text,
                cited_ids=list(record.cited_ids),
                confidence=record.confidence,
                signals=list(record.signals) if record.signals is not None else None,
                max_support_retrieved=max_sup_r,
                max_refute_retrieved=max_ref_r,
                supported_retrieved=supported_r,
                max_support_gold=max_sup_g,
                max_refute_gold=max_ref_g,
                supported_gold=supported_g,
                citation_correct=correct_citations,
                citation_total=len(record.cited_ids),
            )
        )

    n_claims = len(claim_evals)
    n_sup_r = sum(1 for c in claim_evals if c.supported_retrieved)
    gold_observed = [c for c in claim_evals if c.supported_gold is not None]
    n_sup_g = sum(1 for c in gold_observed if c.supported_gold)
    faithful_r: bool | None = (n_sup_r == n_claims) if n_claims > 0 else None
    faithful_g: bool | None = (n_sup_g == len(gold_observed)) if gold_observed else None

    n_cites = sum(c.citation_total for c in claim_evals)
    n_correct_cites = sum(c.citation_correct for c in claim_evals)
    n_claims_with_cite = sum(1 for c in claim_evals if c.citation_correct > 0)
    citation_precision = (n_correct_cites / n_cites) if n_claims > 0 and n_cites > 0 else (0.0 if n_claims > 0 else None)
    citation_recall = (n_claims_with_cite / n_claims) if n_claims > 0 else None

    initial_set = set(output.initial_retrieved_ids)
    final_set = set(output.retrieved_ids)
    if example.gold_passages:
        gold_ids = set(example.gold_passages)
        initial_recall: float | None = len(gold_ids & initial_set) / len(gold_ids)
        final_recall: float | None = len(gold_ids & final_set) / len(gold_ids)
    else:
        initial_recall = None
        final_recall = None

    return ExampleEvaluation(
        system=output.system,
        example_id=example.id,
        dataset=example.dataset,
        correct=correct,
        answer_f1=float(answer_f1),
        answer_group_recall=group_recall,
        abstained=abstained,
        error=output.error,
        cost=float(cost_settings.cost(output.retrieval_calls, output.total_tokens, output.latency_ms)),
        retrieval_calls=output.retrieval_calls,
        edit_calls=output.edit_calls,
        llm_calls=output.llm_calls,
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        latency_ms=output.latency_ms,
        rounds=output.rounds,
        confidence=output.confidence,
        n_claims=n_claims,
        n_supported_retrieved=n_sup_r,
        n_supported_gold=n_sup_g,
        n_gold_assessed=len(gold_observed),
        faithful_retrieved=faithful_r,
        faithful_gold=faithful_g,
        n_cites=n_cites,
        n_correct_cites=n_correct_cites,
        n_claims_with_correct_cite=n_claims_with_cite,
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        retrieval_recall_initial=initial_recall,
        retrieval_recall_final=final_recall,
        claims=claim_evals,
    )


def aggregate_evaluations(evaluations: Sequence[ExampleEvaluation]) -> dict[str, Any]:
    n = len(evaluations)
    if n == 0:
        return {"n_examples": 0}
    n_correct = sum(1 for e in evaluations if e.correct)
    n_abstained = sum(1 for e in evaluations if e.abstained)
    n_errors = sum(1 for e in evaluations if e.error is not None)

    total_claims = sum(e.n_claims for e in evaluations)
    total_sup_r = sum(e.n_supported_retrieved for e in evaluations)
    total_gold_assessed = sum(e.n_gold_assessed for e in evaluations)
    total_sup_g = sum(e.n_supported_gold for e in evaluations)
    n_faithful_r = sum(1 for e in evaluations if e.faithful_retrieved is True)
    n_faithful_g = sum(1 for e in evaluations if e.faithful_gold is True)
    n_with_claims = sum(1 for e in evaluations if e.n_claims > 0)

    total_cites = sum(e.n_cites for e in evaluations)
    total_correct_cites = sum(e.n_correct_cites for e in evaluations)
    total_claims_with_cite = sum(e.n_claims_with_correct_cite for e in evaluations)
    citation_precision = (total_correct_cites / total_cites) if total_cites > 0 else (0.0 if total_claims > 0 else None)
    citation_recall = (total_claims_with_cite / total_claims) if total_claims > 0 else None
    citation_f1 = _f1(citation_precision, citation_recall)

    total_cost = sum(e.cost for e in evaluations)
    total_tokens = sum(e.prompt_tokens + e.completion_tokens for e in evaluations)

    confidences: list[float] = []
    labels: list[float] = []
    for example_eval in evaluations:
        for claim in example_eval.claims:
            label = claim.support_for_calibration()
            if claim.confidence is not None and label is not None:
                confidences.append(float(claim.confidence))
                labels.append(float(label))
    calibration = calibration_metrics(confidences, labels)

    return {
        "n_examples": n,
        "n_correct": n_correct,
        "n_abstained": n_abstained,
        "n_errors": n_errors,
        "abstention_rate": n_abstained / n,
        "coverage": 1.0 - n_abstained / n,
        "correctness": n_correct / n,
        "accuracy": n_correct / n,
        "answer_f1": sum(e.answer_f1 for e in evaluations) / n,
        "answer_group_recall": safe_mean([e.answer_group_recall for e in evaluations]),
        "answer_group_full_coverage": safe_mean(
            [1.0 if (e.answer_group_recall is not None and e.answer_group_recall >= 1.0) else 0.0
             for e in evaluations if e.answer_group_recall is not None]
        ),
        "answer_faithfulness_retrieved": (n_faithful_r / n_with_claims) if n_with_claims else None,
        "faithful_answer_rate_retrieved": n_faithful_r / n,
        "n_faithful_answers_retrieved": n_faithful_r,
        "faithful_answer_rate_gold": (n_faithful_g / n) if total_gold_assessed else None,
        "n_faithful_answers_gold": n_faithful_g,
        "n_answers_with_claims": n_with_claims,
        "n_claims": total_claims,
        "mean_claims_per_answer": total_claims / n,
        "claim_faithfulness_retrieved": (total_sup_r / total_claims) if total_claims else None,
        "unfaithful_claim_rate_retrieved": (1.0 - total_sup_r / total_claims) if total_claims else None,
        "claim_faithfulness_gold": (total_sup_g / total_gold_assessed) if total_gold_assessed else None,
        "unfaithful_claim_rate_gold": (1.0 - total_sup_g / total_gold_assessed) if total_gold_assessed else None,
        "n_claims_gold_assessed": total_gold_assessed,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "citation_f1": citation_f1,
        "n_citations": total_cites,
        "n_correct_citations": total_correct_cites,
        "retrieval_recall_initial": safe_mean([e.retrieval_recall_initial for e in evaluations]),
        "retrieval_recall_final": safe_mean([e.retrieval_recall_final for e in evaluations]),
        "retrieval_calls_mean": sum(e.retrieval_calls for e in evaluations) / n,
        "edit_calls_mean": sum(e.edit_calls for e in evaluations) / n,
        "llm_calls_mean": sum(e.llm_calls for e in evaluations) / n,
        "prompt_tokens_mean": sum(e.prompt_tokens for e in evaluations) / n,
        "completion_tokens_mean": sum(e.completion_tokens for e in evaluations) / n,
        "tokens_mean": total_tokens / n,
        "latency_ms_mean": sum(e.latency_ms for e in evaluations) / n,
        "rounds_mean": sum(e.rounds for e in evaluations) / n,
        "cost_mean": total_cost / n,
        "cost_total": total_cost,
        "cost_per_correct_answer": (total_cost / n_correct) if n_correct > 0 else None,
        "cost_per_faithful_answer_retrieved": (total_cost / n_faithful_r) if n_faithful_r > 0 else None,
        "calibration": calibration,
    }


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
