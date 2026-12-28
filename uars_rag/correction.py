"""Text splicing and monotone-acceptance helpers."""

from __future__ import annotations

from typing import Sequence

from .uncertainty import ClaimState


def replace_span(text: str, start: int, end: int, replacement: str) -> str:
    if start < 0 or end < start or end > len(text):
        raise ValueError(f"Invalid span ({start}, {end}) for text of length {len(text)}.")
    return text[:start] + replacement + text[end:]


def shift_spans(states: Sequence[ClaimState], old_start: int, old_end: int, new_length: int) -> None:
    """Update claim spans after replacing [old_start, old_end) in the answer."""
    delta = new_length - (old_end - old_start)
    for state in states:
        claim = state.claim
        if claim.start >= old_end:
            claim.start += delta
            claim.end += delta


def is_supported(state: ClaimState, support_threshold: float, contradiction_threshold: float) -> bool:
    return state.support >= support_threshold and state.contradiction <= contradiction_threshold


def fidelity_key(
    states: Sequence[ClaimState],
    support_threshold: float,
    contradiction_threshold: float,
) -> tuple[int, float, float]:
    """Lexicographic quality key: number supported, then support, then -contradiction."""
    good = sum(1 for s in states if is_supported(s, support_threshold, contradiction_threshold))
    if not states:
        return 0, 0.0, 0.0
    mean_support = sum(s.support for s in states) / len(states)
    mean_contradiction = sum(s.contradiction for s in states) / len(states)
    return good, mean_support, -mean_contradiction
