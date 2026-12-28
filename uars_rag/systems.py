"""RAG systems under comparison.

`ConfigurableRAG` implements the cumulative experimental ladder:
  verification      : support/contradiction gate, correction from current evidence
  uncertainty       : calibrated risk gate, correction from current evidence
  adaptive          : support-gap adaptive retrieval, fixed limits, then correction
  uars              : calibrated priority, adaptive retrieval, cost-aware stopping,
                      monotone acceptance, optional budget-exhausted abstention
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from .claims import ClaimDecomposer
from .config import CostSettings, UncertaintySettings
from .controller import ClaimController, Usage
from .correction import fidelity_key, replace_span, shift_spans
from .generation import Generator
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .text import extract_citations, normalized_claim, strip_citations
from .types import Claim, ClaimRecord, DatasetExample, Passage, SystemOutput
from .uncertainty import ClaimAssessor, ClaimState, aggregate_confidence

Retriever = BM25Retriever | DenseRetriever | HybridRetriever


def _claim_records(states: Sequence[ClaimState], use_uncertainty: bool) -> list[ClaimRecord]:
    records: list[ClaimRecord] = []
    for state in states:
        claim = state.claim
        records.append(
            ClaimRecord(
                id=claim.id,
                text=claim.text,
                start=claim.start,
                end=claim.end,
                cited_ids=list(claim.cited_ids),
                confidence=(1.0 - state.risk) if use_uncertainty else None,
                signals=(
                    [state.u_model, state.u_evidence, state.u_retrieval, state.u_consistency]
                    if use_uncertainty
                    else None
                ),
            )
        )
    return records


class SinglePassRAG:
    """Naive RAG or Hybrid RAG: retrieve once, generate once, no checks."""

    def __init__(
        self,
        name: str,
        retriever: Retriever,
        generator: Generator,
        initial_k: int,
        report_decomposer: ClaimDecomposer,
    ) -> None:
        self.name = name
        self.retriever = retriever
        self.generator = generator
        self.initial_k = initial_k
        self.report_decomposer = report_decomposer

    def run(self, example: DatasetExample) -> SystemOutput:
        usage = Usage()
        retrieval = self.retriever.retrieve(example.question, k=self.initial_k)
        usage.add_retrieval(retrieval)
        initial_ids = [p.id for p in retrieval.passages]
        generation = self.generator.answer(example.question, retrieval.passages)
        usage.add_generation(generation)
        # Claim decomposition here produces the asserted claims used for
        # evaluation. When an LLM decomposer is configured, charge it to every
        # system so that cost comparisons use a common decomposition basis.
        decomposition = self.report_decomposer.decompose(generation.text)
        usage.add_decomposition(decomposition)
        records = [
            ClaimRecord(
                id=c.id,
                text=c.text,
                start=c.start,
                end=c.end,
                cited_ids=list(c.cited_ids),
                confidence=None,
            )
            for c in decomposition.claims
        ]
        return SystemOutput(
            system=self.name,
            example_id=example.id,
            answer=generation.text,
            initial_retrieved_ids=initial_ids,
            retrieved_ids=initial_ids,
            retrieval_calls=usage.retrieval_calls,
            edit_calls=0,
            llm_calls=usage.llm_calls,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_ms=usage.latency_ms,
            rounds=0,
            abstained=False,
            confidence=None,
            claims=records,
            decisions=[{"step": "generate", "retrieved_ids": initial_ids}],
        )


class ConfigurableRAG:
    def __init__(
        self,
        *,
        name: str,
        retriever: Retriever,
        generator: Generator,
        decomposer: ClaimDecomposer,
        assessor: ClaimAssessor,
        controller: ClaimController,
        uncertainty: UncertaintySettings,
        cost_weights: CostSettings,
        initial_k: int,
        claim_k: int,
        use_uncertainty: bool,
        adaptive: bool,
        cost_aware_stopping: bool,
        monotone_acceptance: bool,
        enable_abstention: bool,
    ) -> None:
        self.name = name
        self.retriever = retriever
        self.generator = generator
        self.decomposer = decomposer
        self.assessor = assessor
        self.controller = controller
        self.uncertainty = uncertainty
        self.cost_weights = cost_weights
        self.initial_k = initial_k
        self.claim_k = claim_k
        self.use_uncertainty = use_uncertainty
        self.adaptive = adaptive
        self.cost_aware_stopping = cost_aware_stopping
        self.monotone_acceptance = monotone_acceptance
        self.enable_abstention = enable_abstention

    def _assess(self, claim: Claim, passages: Sequence[Passage], model_u: float | None) -> ClaimState:
        return self.assessor.assess(claim, passages, claim.cited_ids, model_uncertainty=model_u)

    def _refresh(
        self,
        state: ClaimState,
        tries: dict[str, int],
        decisions: list[dict[str, Any]] | None = None,
        phase: str = "assess",
    ) -> None:
        t = tries.get(state.claim.id, 0)
        state.priority = self.controller.priority(state, t, self.use_uncertainty)
        state.needs_correction = self.controller.needs_correction(state, self.use_uncertainty)
        state.needs_retrieval = self.controller.is_retrieval_candidate(
            state, state.priority, t, self.use_uncertainty
        )
        if decisions is not None:
            decisions.append(
                {
                    "step": phase,
                    "claim_id": state.claim.id,
                    "support": round(state.support, 6),
                    "contradiction": round(state.contradiction, 6),
                    "risk": round(state.risk, 6),
                    "priority": round(state.priority, 6),
                    "tries": t,
                    "needs_correction": state.needs_correction,
                    "needs_retrieval": state.needs_retrieval,
                }
            )

    def _correct_claim(
        self,
        answer: str,
        idx: int,
        states: list[ClaimState],
        seen_passages: Sequence[Passage],
        question: str,
        model_u: float | None,
        usage: Usage,
        tries: dict[str, int],
        decisions: list[dict[str, Any]],
        attempted_at: dict[str, int],
    ) -> tuple[str, list[ClaimState]]:
        state = states[idx]
        self._refresh(state, tries)
        if not state.needs_correction:
            return answer, states
        claim = state.claim
        attempted_at[claim.id] = len(seen_passages)
        if not state.evidence_ids:
            decisions.append(
                {"step": "edit", "claim_id": claim.id, "accepted": False, "reason": "no_evidence"}
            )
            return answer, states
        if claim.end <= claim.start or claim.end > len(answer):
            decisions.append(
                {"step": "edit", "claim_id": claim.id, "accepted": False, "reason": "no_span"}
            )
            return answer, states

        by_id = {p.id: p for p in seen_passages}
        evidence = [by_id[eid] for eid in state.evidence_ids if eid in by_id]
        old_quality = fidelity_key(states, self.uncertainty.tau_S, self.uncertainty.tau_K)
        old_sig = (normalized_claim(claim.text), tuple(claim.cited_ids))

        result = self.generator.rewrite_claim(question, claim.text, evidence)
        usage.add_generation(result)
        usage.edit_calls += 1
        new_text = " ".join(result.text.strip().split())
        new_cited = extract_citations(new_text)
        new_sig = (normalized_claim(new_text), tuple(new_cited))
        if not new_text or new_sig == old_sig:
            decisions.append(
                {"step": "edit", "claim_id": claim.id, "accepted": False, "reason": "unchanged"}
            )
            return answer, states

        old_start, old_end = claim.start, claim.end
        candidate = Claim(
            id=claim.id,
            text=strip_citations(new_text),
            start=old_start,
            end=old_start + len(new_text),
            cited_ids=new_cited,
        )
        new_state = self._assess(candidate, seen_passages, model_u)
        candidate_states = list(states)
        candidate_states[idx] = new_state
        new_quality = fidelity_key(candidate_states, self.uncertainty.tau_S, self.uncertainty.tau_K)

        accepted = True
        reason = "monotone_off"
        if self.monotone_acceptance:
            # Strict lexicographic improvement: more supported claims, or equal
            # supported count with higher mean support / lower contradiction.
            accepted = new_quality > old_quality
            reason = "monotone_accept" if accepted else "monotone_reject"

        if not accepted:
            decisions.append(
                {
                    "step": "edit",
                    "claim_id": claim.id,
                    "old": claim.text,
                    "new": new_text,
                    "accepted": False,
                    "reason": reason,
                    "old_quality": list(old_quality),
                    "new_quality": list(new_quality),
                }
            )
            return answer, states

        new_answer = replace_span(answer, old_start, old_end, new_text)
        candidate.start, candidate.end = old_start, old_start + len(new_text)
        new_state.claim = candidate
        others = [s for j, s in enumerate(states) if j != idx]
        shift_spans(others, old_start, old_end, len(new_text))
        states[idx] = new_state
        self._refresh(new_state, tries)
        decisions.append(
            {
                "step": "edit",
                "claim_id": claim.id,
                "old": claim.text,
                "new": new_text,
                "accepted": True,
                "reason": reason,
            }
        )
        return new_answer, states

    def run(self, example: DatasetExample) -> SystemOutput:
        usage = Usage()
        decisions: list[dict[str, Any]] = []
        question = example.question
        retrieval = self.retriever.retrieve(question, k=self.initial_k)
        usage.add_retrieval(retrieval)
        initial_ids = [p.id for p in retrieval.passages]
        seen: dict[str, Passage] = {}
        for passage in retrieval.passages:
            seen.setdefault(passage.id, passage)

        generation = self.generator.answer(question, retrieval.passages)
        usage.add_generation(generation)
        answer = generation.text
        model_u = None
        if generation.mean_logprob is not None:
            model_u = max(0.0, min(1.0, 1.0 - math.exp(min(0.0, generation.mean_logprob))))

        decomposition = self.decomposer.decompose(answer)
        usage.add_decomposition(decomposition)
        states = [self._assess(c, list(seen.values()), model_u) for c in decomposition.claims]
        tries: dict[str, int] = {c.id: 0 for c in decomposition.claims}
        attempted_at: dict[str, int] = {}
        for state in states:
            self._refresh(state, tries, decisions, phase="assess_initial")

        stop_reason: str | None = None
        low_progress = 0

        if self.adaptive and states:
            while True:
                if usage.rounds >= self.controller.c.max_rounds:
                    stop_reason = "max_rounds"
                    break
                if self.controller.budget_exhausted(usage):
                    stop_reason = "budget"
                    break
                candidates: list[int] = []
                for idx, state in enumerate(states):
                    self._refresh(state, tries)
                    if state.needs_retrieval:
                        candidates.append(idx)
                if not candidates:
                    stop_reason = "claims_sufficient"
                    break
                idx = max(candidates, key=lambda i: (states[i].priority, -i))
                state = states[idx]
                old_mean_risk = sum(s.risk for s in states) / len(states)
                old_calls = usage.retrieval_calls
                old_tokens = usage.total_tokens
                old_latency = usage.latency_ms

                query = self.controller.claim_to_query(state.claim.text, question)
                fetch_k = self.claim_k + len(seen)
                new_result = self.retriever.retrieve(query, k=fetch_k)
                usage.add_retrieval(new_result)
                added: list[Passage] = []
                for passage in new_result.passages:
                    if passage.id not in seen:
                        seen[passage.id] = passage
                        added.append(passage)
                        if len(added) >= self.claim_k:
                            break
                decisions.append(
                    {
                        "step": "retrieve",
                        "claim_id": state.claim.id,
                        "query": query,
                        "new_ids": [p.id for p in added],
                        "retrieval_calls": usage.retrieval_calls,
                    }
                )
                if not added:
                    stop_reason = "no_new_evidence"
                    break

                tries[state.claim.id] = tries.get(state.claim.id, 0) + 1
                usage.rounds += 1
                new_state = self._assess(state.claim, list(seen.values()), model_u)
                states[idx] = new_state
                self._refresh(new_state, tries, decisions, phase="reassess")
                if new_state.needs_correction:
                    answer, states = self._correct_claim(
                        answer, idx, states, list(seen.values()), question, model_u,
                        usage, tries, decisions, attempted_at,
                    )

                new_mean_risk = sum(s.risk for s in states) / len(states)
                delta_risk = old_mean_risk - new_mean_risk
                if self.cost_aware_stopping:
                    step_cost = self.cost_weights.cost(
                        usage.retrieval_calls - old_calls,
                        usage.total_tokens - old_tokens,
                        usage.latency_ms - old_latency,
                    )
                    stop, low_progress, reason = self.controller.marginal_stop(
                        delta_risk, step_cost, low_progress
                    )
                    if stop:
                        stop_reason = reason
                        decisions.append(
                            {
                                "step": "stop",
                                "reason": reason,
                                "delta_risk": round(delta_risk, 6),
                                "step_cost": round(step_cost, 6),
                            }
                        )
                        break

        if states:
            # Final correction pass over every claim that still needs an edit and
            # has not already been attempted against the same evidence pool.
            for state in states:
                self._refresh(state, tries)
            order = sorted(
                range(len(states)),
                key=lambda i: (
                    -self.controller.priority(states[i], tries[states[i].claim.id], self.use_uncertainty),
                    i,
                ),
            )
            for idx in order:
                state = states[idx]
                self._refresh(state, tries)
                if not state.needs_correction:
                    continue
                if attempted_at.get(state.claim.id) == len(seen):
                    continue
                answer, states = self._correct_claim(
                    answer, idx, states, list(seen.values()), question, model_u,
                    usage, tries, decisions, attempted_at,
                )

        confidence: float | None = None
        if self.use_uncertainty and states:
            confidence = aggregate_confidence(
                [1.0 - s.risk for s in states],
                method=self.uncertainty.confidence_aggregation,
            )

        abstained = False
        records = _claim_records(states, self.use_uncertainty)
        if (
            self.enable_abstention
            and self.use_uncertainty
            and confidence is not None
            and confidence < self.uncertainty.tau_abstain
            and (stop_reason in {"budget", "max_rounds", "marginal_benefit", "no_new_evidence"}
                 or self.controller.budget_exhausted(usage))
        ):
            abstained = True
            records = []
            answer = "I cannot answer this question confidently from the available evidence."
            decisions.append(
                {"step": "abstain", "confidence": round(confidence, 6), "stop_reason": stop_reason}
            )

        if stop_reason is not None:
            decisions.append({"step": "stop", "reason": stop_reason})

        return SystemOutput(
            system=self.name,
            example_id=example.id,
            answer=answer,
            initial_retrieved_ids=initial_ids,
            retrieved_ids=list(seen.keys()),
            retrieval_calls=usage.retrieval_calls,
            edit_calls=usage.edit_calls,
            llm_calls=usage.llm_calls,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_ms=usage.latency_ms,
            rounds=usage.rounds,
            abstained=abstained,
            confidence=confidence,
            claims=records,
            decisions=decisions,
        )
