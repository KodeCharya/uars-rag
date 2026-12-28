"""Claim evidence scoring, uncertainty signals, and logistic risk combination."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from .config import UncertaintySettings
from .text import content_tokens
from .types import Claim, EvidenceScore, Passage
from .verification import Verifier

FEATURE_NAMES = ["U_model", "U_evidence", "U_retrieval", "U_consistency"]


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


class RiskModel:
    """Logistic combiner: sigmoid(w0 + sum_i w_i * signal_i)."""

    def __init__(self, weights: Sequence[float]) -> None:
        weights = [float(w) for w in weights]
        if len(weights) != 5:
            raise ValueError("RiskModel needs 5 weights: intercept + 4 signals.")
        self.weights = weights

    @property
    def intercept(self) -> float:
        return self.weights[0]

    def predict(self, signals: Sequence[float]) -> float:
        if len(signals) != 4:
            raise ValueError("RiskModel expects 4 signal values.")
        z = self.weights[0] + sum(w * float(x) for w, x in zip(self.weights[1:], signals))
        return _sigmoid(z)

    def predict_batch(self, rows: Sequence[Sequence[float]]) -> list[float]:
        return [self.predict(row) for row in rows]

    def fit(
        self,
        rows: Sequence[Sequence[float]],
        labels: Sequence[int | float],
        l2: float = 0.01,
        max_iter: int = 500,
    ) -> "RiskModel":
        """Fit by L2-regularized maximum likelihood (L-BFGS-B)."""
        if len(rows) != len(labels) or not rows:
            raise ValueError("Fit needs non-empty aligned rows and labels.")
        if any(len(r) != 4 for r in rows):
            raise ValueError("Every training row must have 4 signal values.")
        ys = [float(y) for y in labels]
        if any(y not in (0.0, 1.0) for y in ys):
            raise ValueError("Labels must be 0 or 1.")
        try:
            from scipy.optimize import minimize
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("RiskModel.fit requires scipy.") from exc

        def objective(theta: Any) -> tuple[float, Any]:
            import numpy as np

            w = np.asarray(theta, dtype=float)
            z = w[0] + np.asarray(rows, dtype=float) @ w[1:]
            # Stable log-loss.
            loss = float(np.mean(np.logaddexp(0.0, z) - np.asarray(ys) * z))
            loss += 0.5 * l2 * float(np.sum(w[1:] ** 2))
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
            grad_z = (p - np.asarray(ys)) / len(ys)
            grad = np.empty_like(w)
            grad[0] = float(np.sum(grad_z))
            grad[1:] = np.asarray(rows, dtype=float).T @ grad_z + l2 * w[1:]
            return loss, grad

        result = minimize(objective, x0=[0.0] * 5, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
        if not result.success and not result.x.any():
            raise RuntimeError(f"Risk model fit failed: {result.message}")
        self.weights = [float(v) for v in result.x]
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"weights": list(self.weights), "features": FEATURE_NAMES}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RiskModel":
        return cls(data["weights"])


@dataclass
class ClaimState:
    claim: Claim
    evidence_ids: list[str] = field(default_factory=list)
    evidence_scores: dict[str, EvidenceScore] = field(default_factory=dict)
    support: float = 0.0
    contradiction: float = 0.0
    u_model: float = 0.5
    u_model_available: bool = False
    u_evidence: float = 1.0
    u_retrieval: float = 1.0
    u_consistency: float = 0.0
    risk: float = 0.5
    priority: float = 0.0
    needs_correction: bool = False
    needs_retrieval: bool = False


class ClaimAssessor:
    """Assigns evidence to a claim, verifies it, and computes uncertainty signals."""

    def __init__(self, verifier: Verifier, risk_model: RiskModel, settings: UncertaintySettings) -> None:
        self.verifier = verifier
        self.risk_model = risk_model
        self.settings = settings

    def assess(
        self,
        claim: Claim,
        passages: Sequence[Passage],
        cited_ids: Sequence[str] | None = None,
        model_uncertainty: float | None = None,
    ) -> ClaimState:
        cited_ids = list(cited_ids or claim.cited_ids or [])
        by_id: dict[str, Passage] = {}
        for passage in passages:
            by_id.setdefault(passage.id, passage)
        cited_passages = [by_id[cid] for cid in cited_ids if cid in by_id]

        # Preselect candidates by lexical overlap to limit NLI calls, while always
        # keeping explicitly cited passages.
        c_tokens = set(content_tokens(claim.text))
        ranked = sorted(
            passages,
            key=lambda p: (
                -len(c_tokens & set(content_tokens(p.text + " " + p.title))),
                p.id,
            ),
        )
        limit = max(self.settings.evidence_per_claim * 3, len(cited_passages) + self.settings.evidence_per_claim)
        candidates: dict[str, Passage] = {p.id: p for p in cited_passages}
        for passage in ranked[:limit]:
            candidates.setdefault(passage.id, passage)

        scores: dict[str, EvidenceScore] = {}
        for passage in candidates.values():
            scores[passage.id] = self.verifier.score(claim.text, passage.text)

        # Evidence set: cited passages first, then highest verifier relevance.
        chosen: list[Passage] = []
        added: set[str] = set()
        for passage in cited_passages:
            if passage.id not in added:
                chosen.append(passage)
                added.add(passage.id)
        ranked_candidates = sorted(
            candidates.values(),
            key=lambda p: (
                -(max(scores[p.id].support, scores[p.id].refute) + 0.25 * scores[p.id].neutral),
                p.id,
            ),
        )
        cap = max(self.settings.evidence_per_claim, len(cited_passages))
        for passage in ranked_candidates:
            if len(chosen) >= cap:
                break
            if passage.id not in added:
                chosen.append(passage)
                added.add(passage.id)

        support = 1.0
        contradiction = 1.0
        for passage in chosen:
            score = scores[passage.id]
            support *= 1.0 - _clamp(score.support)
            contradiction *= 1.0 - _clamp(score.refute)
        s_val = 1.0 - support
        k_val = 1.0 - contradiction
        if chosen:
            relevance = max(
                1.0 - 0.5 * (scores[p.id].neutral + scores[p.id].refute)
                for p in chosen
            )
            relevance = max(0.0, min(1.0, relevance))
            u_retrieval = 1.0 - relevance
        else:
            u_retrieval = 1.0

        u_model_available = model_uncertainty is not None
        u_model = _clamp(model_uncertainty) if u_model_available else 0.5
        u_evidence = 1.0 - s_val
        u_consistency = k_val
        risk = self.risk_model.predict([u_model, u_evidence, u_retrieval, u_consistency])
        return ClaimState(
            claim=claim,
            evidence_ids=[p.id for p in chosen],
            evidence_scores={p.id: scores[p.id] for p in chosen},
            support=s_val,
            contradiction=k_val,
            u_model=u_model,
            u_model_available=u_model_available,
            u_evidence=u_evidence,
            u_retrieval=u_retrieval,
            u_consistency=u_consistency,
            risk=_clamp(risk),
        )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def aggregate_confidence(confidences: Sequence[float], method: str = "min") -> float:
    values = [_clamp(c) for c in confidences]
    if not values:
        return 1.0
    if method == "min":
        return min(values)
    if method == "mean":
        return sum(values) / len(values)
    raise ValueError(f"Unknown confidence aggregation: {method}")
