"""Cross-fitted calibration of the claim-risk combiner.

The workflow is:
  1. Run a system that uses uncertainty (`uncertainty_rag` or `uars_rag`) on a
     calibration split.
  2. Read claim signals and support labels from `evaluations.jsonl`.
  3. Fit weights, inspect cross-fitted ECE/Brier/AUROC, then copy the fitted
     weights into `uncertainty.weights` for the held-out test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .data import read_jsonl
from .metrics import calibration_metrics
from .tracking import atomic_write_json
from .uncertainty import FEATURE_NAMES, RiskModel


def extract_claim_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Extract claims with calibrated signals and a binary support label."""
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            path = path / "evaluations.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Evaluation file not found: {path}")
        for record in read_jsonl(path):
            for claim in record.get("claims", []):
                signals = claim.get("signals")
                if not signals or len(signals) != 4:
                    continue
                if claim.get("supported_gold") is not None:
                    label = 1 if claim["supported_gold"] else 0
                elif claim.get("supported_retrieved") is not None:
                    label = 1 if claim["supported_retrieved"] else 0
                else:
                    continue
                rows.append(
                    {
                        "system": record.get("system"),
                        "example_id": record.get("example_id"),
                        "claim_id": claim.get("claim_id"),
                        "signals": [float(x) for x in signals],
                        "label": label,
                    }
                )
    return rows


def cross_fitted_predictions(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int | float],
    folds: int = 5,
    l2: float = 0.01,
    seed: int = 13,
) -> tuple[list[float], list[list[float]], int]:
    """Return out-of-fold risk predictions, fold weights, and folds used."""
    n = len(rows)
    if n != len(labels) or n < 2:
        raise ValueError("Cross-fitting needs at least two aligned rows and labels.")
    k = max(2, min(int(folds), n))
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    splits = np.array_split(order, k)
    predictions = [0.5] * n
    fold_weights: list[list[float]] = []
    for test_idx in splits:
        test_set = set(int(i) for i in test_idx)
        train_rows = [rows[i] for i in range(n) if i not in test_set]
        train_labels = [labels[i] for i in range(n) if i not in test_set]
        model = RiskModel([0.0, 0.0, 0.0, 0.0, 0.0]).fit(train_rows, train_labels, l2=l2)
        fold_weights.append(list(model.weights))
        for i in test_idx:
            predictions[int(i)] = model.predict(rows[int(i)])
    return predictions, fold_weights, k


def fit_and_evaluate(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int | float],
    folds: int = 5,
    l2: float = 0.01,
    seed: int = 13,
) -> dict[str, Any]:
    n = len(rows)
    if n != len(labels) or n < 2:
        raise ValueError("Calibration needs at least two aligned rows and labels.")
    full = RiskModel([0.0, 0.0, 0.0, 0.0, 0.0]).fit(rows, labels, l2=l2)
    predictions, fold_weights, used_folds = cross_fitted_predictions(
        rows, labels, folds=folds, l2=l2, seed=seed
    )
    in_sample = full.predict_batch(rows)
    return {
        "weights": list(full.weights),
        "features": FEATURE_NAMES,
        "n": n,
        "folds": used_folds,
        "l2": l2,
        "seed": seed,
        "in_sample": calibration_metrics(in_sample, labels),
        "cross_fitted": calibration_metrics(predictions, labels),
        "fold_weights": fold_weights,
    }


def fit_from_evaluation_files(
    paths: Sequence[str | Path],
    folds: int = 5,
    l2: float = 0.01,
    seed: int = 13,
) -> dict[str, Any]:
    rows = extract_claim_rows(paths)
    if not rows:
        raise ValueError("No claims with four uncertainty signals and support labels were found.")
    result = fit_and_evaluate(
        [r["signals"] for r in rows],
        [r["label"] for r in rows],
        folds=folds,
        l2=l2,
        seed=seed,
    )
    result["source_files"] = [str(p) for p in paths]
    result["n_claims"] = len(rows)
    return result


def save_risk_model(fit_result: dict[str, Any], path: str | Path) -> None:
    payload = {
        "weights": fit_result["weights"],
        "features": fit_result.get("features", FEATURE_NAMES),
        "fit_summary": {
            "n": fit_result.get("n"),
            "folds": fit_result.get("folds"),
            "l2": fit_result.get("l2"),
            "seed": fit_result.get("seed"),
            "cross_fitted": fit_result.get("cross_fitted"),
        },
    }
    atomic_write_json(path, payload)
