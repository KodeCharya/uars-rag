"""Claim-level retrieval priority, gates, budgets, and stopping rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import ControllerSettings, UncertaintySettings
from .text import content_tokens, strip_citations
from .uncertainty import ClaimState


@dataclass
class Usage:
    retrieval_calls: int = 0
    edit_calls: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    rounds: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add_generation(self, result: Any) -> None:
        self.llm_calls += int(getattr(result, "llm_calls", 0) or 0)
        self.prompt_tokens += int(getattr(result, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(result, "completion_tokens", 0) or 0)
        self.latency_ms += float(getattr(result, "latency_ms", 0.0) or 0.0)

    def add_retrieval(self, result: Any) -> None:
        self.retrieval_calls += int(getattr(result, "calls", 1) or 1)
        self.latency_ms += float(getattr(result, "latency_ms", 0.0) or 0.0)

    def add_decomposition(self, result: Any) -> None:
        self.llm_calls += int(getattr(result, "llm_calls", 0) or 0)
        self.prompt_tokens += int(getattr(result, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(result, "completion_tokens", 0) or 0)
        self.latency_ms += float(getattr(result, "latency_ms", 0.0) or 0.0)


class ClaimController:
    def __init__(
        self,
        uncertainty: UncertaintySettings,
        controller: ControllerSettings,
        cost_weights: Any,
    ) -> None:
        self.u = uncertainty
        self.c = controller
        self.cost_weights = cost_weights

    def priority(self, state: ClaimState, tries: int, use_uncertainty: bool) -> float:
        """Priority P(c) = risk * (1-S) * (1+alpha*K) / (1+tries).

        With use_uncertainty=False, the calibrated risk factor is omitted. The
        remaining score is a support-gap ranking used by the adaptive baseline.
        """
        base = state.risk if use_uncertainty else 1.0
        return base * (1.0 - state.support) * (1.0 + self.u.alpha * state.contradiction) / (1.0 + max(0, tries))

    def needs_correction(self, state: ClaimState, use_uncertainty: bool) -> bool:
        if use_uncertainty:
            return (state.risk > self.u.tau_U and state.support < self.u.tau_S) or (
                state.contradiction > self.u.tau_K
            )
        return state.support < self.u.tau_S or state.contradiction > self.u.tau_K

    def is_retrieval_candidate(
        self,
        state: ClaimState,
        priority: float,
        tries: int,
        use_uncertainty: bool,
    ) -> bool:
        if tries >= self.c.max_tries_per_claim:
            return False
        if state.support >= self.u.tau_S and state.contradiction <= self.u.tau_K:
            return False
        if use_uncertainty and priority <= self.u.tau_P:
            return False
        return True

    def budget_exhausted(self, usage: Usage) -> bool:
        if usage.retrieval_calls >= self.c.max_retrieval_calls:
            return True
        if usage.llm_calls >= self.c.max_llm_calls:
            return True
        if self.c.token_budget > 0 and usage.total_tokens >= self.c.token_budget:
            return True
        if usage.rounds >= self.c.max_rounds:
            return True
        return False

    def marginal_stop(
        self,
        delta_risk: float,
        step_cost: float,
        low_progress_count: int,
    ) -> tuple[bool, int, str | None]:
        """Return (stop, updated_count, reason) after a retrieval/update step."""
        count = low_progress_count + 1 if delta_risk <= self.c.min_risk_reduction else 0
        if count >= self.c.no_progress_patience:
            return True, count, "marginal_benefit"
        if self.c.min_benefit_per_cost > 0:
            ratio = delta_risk / max(step_cost, 1e-12)
            if ratio < self.c.min_benefit_per_cost:
                return True, count, "marginal_benefit"
        return False, count, None

    @staticmethod
    def claim_to_query(claim_text: str, question: str) -> str:
        """Build a retrieval query centred on the unsupported claim."""
        claim_clean = strip_citations(claim_text).strip()
        claim_tokens = content_tokens(claim_clean)
        if not claim_clean:
            return question
        extra: list[str] = []
        seen = set(claim_tokens)
        for token in content_tokens(question):
            if token not in seen:
                seen.add(token)
                extra.append(token)
        return " ".join([claim_clean] + extra) if extra else claim_clean
