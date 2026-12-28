"""Metric helpers: QA scoring, calibration, selective risk, and summaries."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

import numpy as np

from .text import normalize_answer, tokenize


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def is_correct_answer(prediction: str, gold_answers: Sequence[str]) -> bool:
    """Containment accuracy after answer normalization (short-answer QA)."""
    if not gold_answers:
        return False
    pred = normalize_answer(prediction)
    if not pred:
        return False
    for answer in gold_answers:
        gold = normalize_answer(answer)
        if gold and (gold in pred or pred in gold):
            return True
    return False


def answer_group_recall(prediction: str, groups: Sequence[Sequence[str]]) -> float | None:
    """Mean fraction of disambiguated answer groups hit by a prediction.

    ASQA evaluates long-form answers against several short-answer groups. A
    group is hit when at least one of its short answers is contained in the
    prediction after normalization. This is a harness proxy, not the official
    ALCE/ASQA metric.
    """
    valid = [list(group) for group in groups if group]
    if not valid:
        return None
    hits = sum(1 for group in valid if is_correct_answer(prediction, group))
    return hits / len(valid)


def best_token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    if not gold_answers:
        return 0.0
    return max(token_f1(prediction, gold) for gold in gold_answers)


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank for ties
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = 0
    precision_sum = 0.0
    for rank, label in enumerate(y, 1):
        if label == 1:
            tp += 1
            precision_sum += tp / rank
    return precision_sum / positives


def calibration_metrics(
    confidences: Sequence[float],
    labels: Sequence[int | float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """AUROC, AUPRC, ECE, Brier, and risk-coverage for claim confidence scores.

    A label of 1 means the claim is supported; a label of 0 means unsupported.
    AUROC/AUPRC use confidence as the score for the positive (supported) class.
    """
    if len(confidences) != len(labels):
        raise ValueError("confidences and labels must be aligned.")
    n = len(confidences)
    empty = {
        "n": 0,
        "auroc": None,
        "auprc": None,
        "ece": None,
        "brier": None,
        "mean_confidence": None,
        "empirical_accuracy": None,
        "aurc": None,
        "risk_coverage": {},
        "reliability_bins": [],
    }
    if n == 0:
        return empty
    probs = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    y = np.asarray(labels, dtype=float)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be binary.")
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        conf_mean = float(probs[mask].mean())
        acc_mean = float(y[mask].mean())
        ece += (count / n) * abs(acc_mean - conf_mean)
        bins.append(
            {
                "lower": lo,
                "upper": hi,
                "count": count,
                "mean_confidence": conf_mean,
                "empirical_accuracy": acc_mean,
            }
        )
    order = np.argsort(-probs, kind="mergesort")
    y_sorted = y[order]
    prefix_risk = 1.0 - np.cumsum(y_sorted) / np.arange(1, n + 1)
    risk_coverage: dict[str, float] = {}
    for cov in (0.25, 0.5, 0.75, 0.9, 1.0):
        k = max(1, int(math.ceil(cov * n)))
        risk_coverage[str(cov)] = float(1.0 - y_sorted[:k].mean())
    return {
        "n": n,
        "auroc": _auroc(y, probs),
        "auprc": _average_precision(y, probs),
        "ece": float(ece),
        "brier": float(np.mean((probs - y) ** 2)),
        "mean_confidence": float(probs.mean()),
        "empirical_accuracy": float(y.mean()),
        "aurc": float(prefix_risk.mean()),
        "risk_coverage": risk_coverage,
        "reliability_bins": bins,
    }


def safe_mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return None
    return sum(clean) / len(clean)
