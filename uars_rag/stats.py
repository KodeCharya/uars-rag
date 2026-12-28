"""Paired statistical tests and bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Sequence

import numpy as np


def _paired_arrays(
    baseline: Sequence[float | None],
    proposed: Sequence[float | None],
) -> tuple[np.ndarray, np.ndarray]:
    if len(baseline) != len(proposed):
        raise ValueError("Paired samples must have equal length.")
    b_vals: list[float] = []
    p_vals: list[float] = []
    for b, p in zip(baseline, proposed):
        if b is None or p is None:
            continue
        bf, pf = float(b), float(p)
        if math.isnan(bf) or math.isnan(pf):
            continue
        b_vals.append(bf)
        p_vals.append(pf)
    return np.asarray(b_vals, dtype=float), np.asarray(p_vals, dtype=float)


def paired_bootstrap_ci(
    baseline: Sequence[float | None],
    proposed: Sequence[float | None],
    n_boot: int = 10000,
    confidence: float = 0.95,
    seed: int = 13,
) -> dict[str, Any]:
    """Bootstrap the mean paired difference (proposed - baseline)."""
    b, p = _paired_arrays(baseline, proposed)
    n = len(b)
    if n == 0:
        return {
            "n": 0, "baseline_mean": None, "proposed_mean": None, "diff": None,
            "ci_low": None, "ci_high": None, "p_value": None, "n_boot": 0,
        }
    diff = p - b
    point = float(diff.mean())
    if n_boot <= 0:
        return {
            "n": n, "baseline_mean": float(b.mean()), "proposed_mean": float(p.mean()),
            "diff": point, "ci_low": None, "ci_high": None, "p_value": None, "n_boot": 0,
        }
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    batch = 1000
    for start in range(0, n_boot, batch):
        end = min(n_boot, start + batch)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)
    alpha = 1.0 - confidence
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_value = 2.0 * min(float(np.mean(boot_means <= 0.0)), float(np.mean(boot_means >= 0.0)))
    p_value = min(1.0, max(0.0, p_value))
    return {
        "n": n,
        "baseline_mean": float(b.mean()),
        "proposed_mean": float(p.mean()),
        "diff": point,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_value,
        "n_boot": n_boot,
    }


def mcnemar_test(
    baseline_binary: Sequence[int | float | None],
    proposed_binary: Sequence[int | float | None],
) -> dict[str, Any]:
    """Exact two-sided McNemar test for paired binary outcomes."""
    b_vals: list[int] = []
    p_vals: list[int] = []
    for b, p in zip(baseline_binary, proposed_binary):
        if b is None or p is None:
            continue
        b_vals.append(int(float(b) >= 0.5))
        p_vals.append(int(float(p) >= 0.5))
    if len(b_vals) != len(p_vals):
        raise ValueError("Paired samples must have equal length.")
    b01 = sum(1 for b, p in zip(b_vals, p_vals) if b == 0 and p == 1)  # proposed better
    b10 = sum(1 for b, p in zip(b_vals, p_vals) if b == 1 and p == 0)  # proposed worse
    n_disc = b01 + b10
    if n_disc == 0:
        p_value = 1.0
        statistic = 0.0
    else:
        p_value = _exact_binomial_two_sided(b01, n_disc)
        statistic = (abs(b01 - b10) - 1.0) ** 2 / n_disc
    return {
        "n": len(b_vals),
        "n_baseline_correct": sum(b_vals),
        "n_proposed_correct": sum(p_vals),
        "proposed_only_correct": b01,
        "baseline_only_correct": b10,
        "n_discordant": n_disc,
        "statistic": statistic,
        "p_value": p_value,
    }


def _exact_binomial_two_sided(successes: int, trials: int) -> float:
    if trials <= 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        result = binomtest(successes, trials, p=0.5, alternative="two-sided")
        return float(result.pvalue)
    except Exception:
        # Exact fallback: sum probabilities of outcomes no more likely than observed.
        probs = [math.comb(trials, k) / (2 ** trials) for k in range(trials + 1)]
        observed = probs[successes]
        return min(1.0, sum(p for p in probs if p <= observed + 1e-15))


def wilcoxon_signed_rank(
    baseline: Sequence[float | None],
    proposed: Sequence[float | None],
) -> dict[str, Any]:
    b, p = _paired_arrays(baseline, proposed)
    diff = p - b
    diff = diff[diff != 0]
    if len(diff) == 0:
        return {"n": 0, "statistic": None, "p_value": 1.0}
    try:
        from scipy.stats import wilcoxon

        result = wilcoxon(diff, alternative="two-sided")
        return {"n": int(len(diff)), "statistic": float(result.statistic), "p_value": float(result.pvalue)}
    except Exception as exc:
        return {"n": int(len(diff)), "statistic": None, "p_value": None, "error": str(exc)}


def holm_bonferroni(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni adjusted p-values, preserving keys."""
    valid = {k: float(v) for k, v in p_values.items() if v is not None and not math.isnan(float(v))}
    adjusted: dict[str, float | None] = {k: None for k in p_values}
    m = len(valid)
    running = 0.0
    for rank, (key, p) in enumerate(sorted(valid.items(), key=lambda item: item[1]), 1):
        value = min(1.0, (m - rank + 1) * p)
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def compare_record_maps(
    baseline: dict[str, dict[str, Any]],
    proposed: dict[str, dict[str, Any]],
    metrics: Iterable[str],
    n_boot: int = 10000,
    confidence: float = 0.95,
    seed: int = 13,
    binary_metrics: Iterable[str] = ("correct",),
) -> dict[str, Any]:
    """Compare two systems' per-example records aligned by example id."""
    metrics = list(metrics)
    binary_set = set(binary_metrics)
    common_ids = sorted(set(baseline) & set(proposed))
    comparison: dict[str, dict[str, Any]] = {}
    p_for_holm: dict[str, float | None] = {}
    for metric in metrics:
        b_vals = [baseline[i].get(metric) for i in common_ids]
        p_vals = [proposed[i].get(metric) for i in common_ids]
        boot = paired_bootstrap_ci(b_vals, p_vals, n_boot=n_boot, confidence=confidence, seed=seed)
        entry = dict(boot)
        entry["metric"] = metric
        if metric in binary_set:
            mcnemar = mcnemar_test(b_vals, p_vals)
            entry["mcnemar"] = mcnemar
            entry["p_value"] = mcnemar["p_value"]
            entry["test"] = "mcnemar_exact"
        else:
            entry["test"] = "paired_bootstrap"
        comparison[metric] = entry
        p_for_holm[metric] = entry.get("p_value")
    adjusted = holm_bonferroni(p_for_holm)
    for metric, adj in adjusted.items():
        comparison[metric]["p_value_holm"] = adj
    return {
        "n_common_examples": len(common_ids),
        "comparison": comparison,
        "holm_family_size": sum(1 for v in p_for_holm.values() if v is not None),
        "n_bootstrap": n_boot,
        "bootstrap_seed": seed,
        "confidence": confidence,
    }


def random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
