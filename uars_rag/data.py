"""Canonical JSONL dataset loading, sampling, and hashing."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

from .types import DatasetExample, Passage


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object.")
            records.append(obj)
    return records


def write_jsonl_atomic(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_corpus(path: str | Path) -> list[Passage]:
    records = read_jsonl(path)
    passages: list[Passage] = []
    seen: set[str] = set()
    for i, record in enumerate(records):
        pid = str(record.get("id", "")).strip()
        text = str(record.get("text", "")).strip()
        if not pid:
            raise ValueError(f"Corpus record {i} has no id.")
        if not text:
            raise ValueError(f"Corpus record {pid!r} has no text.")
        if pid in seen:
            raise ValueError(f"Duplicate corpus id: {pid!r}")
        seen.add(pid)
        metadata = record.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Corpus record {pid!r} metadata must be an object.")
        passages.append(
            Passage(
                id=pid,
                text=text,
                title=str(record.get("title", "") or ""),
                metadata=metadata,
            )
        )
    return passages


def load_examples(path: str | Path) -> list[DatasetExample]:
    records = read_jsonl(path)
    examples: list[DatasetExample] = []
    seen: set[str] = set()
    for i, record in enumerate(records):
        eid = str(record.get("id", "")).strip()
        question = str(record.get("question", "")).strip()
        if not eid:
            raise ValueError(f"Example record {i} has no id.")
        if not question:
            raise ValueError(f"Example record {eid!r} has no question.")
        if eid in seen:
            raise ValueError(f"Duplicate example id: {eid!r}")
        seen.add(eid)
        answers = record.get("answers") or []
        if isinstance(answers, str):
            answers = [answers]
        gold_passages = record.get("gold_passages") or []
        if isinstance(gold_passages, str):
            gold_passages = [gold_passages]
        metadata = record.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Example record {eid!r} metadata must be an object.")
        examples.append(
            DatasetExample(
                id=eid,
                question=question,
                dataset=str(record.get("dataset", "unknown")),
                answers=[str(a) for a in answers],
                gold_passages=[str(g) for g in gold_passages],
                gold_label=record.get("gold_label"),
                task_type=str(record.get("task_type", "qa")),
                metadata=metadata,
            )
        )
    return examples


def sample_examples(
    examples: list[DatasetExample],
    max_examples: int,
    seed: int,
) -> list[DatasetExample]:
    """Deterministically sample examples, stratified by dataset name.

    Sampling is round-robin over shuffled dataset groups so small datasets are
    not squeezed out by large ones. Order of the returned list is reproducible.
    """
    if max_examples <= 0 or max_examples >= len(examples):
        return list(examples)
    groups: "OrderedDict[str, list[DatasetExample]]" = OrderedDict()
    for example in examples:
        groups.setdefault(example.dataset, []).append(example)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    names = sorted(groups)
    rng.shuffle(names)
    chosen: list[DatasetExample] = []
    index = {name: 0 for name in names}
    while len(chosen) < max_examples:
        progressed = False
        for name in names:
            group = groups[name]
            pos = index[name]
            if pos < len(group) and len(chosen) < max_examples:
                chosen.append(group[pos])
                index[name] = pos + 1
                progressed = True
        if not progressed:
            break
    # Restore deterministic order by dataset and original id so output does not
    # depend on shuffle details beyond membership.
    chosen.sort(key=lambda ex: (ex.dataset, ex.id))
    return chosen


def split_examples(
    examples: list[DatasetExample],
    calibration_fraction: float = 0.5,
    seed: int = 13,
) -> tuple[list[DatasetExample], list[DatasetExample]]:
    """Deterministically split examples into calibration and test sets, stratified by dataset.

    Every dataset with at least two examples contributes at least one example to
    both sides. The split is based only on IDs and the seed, so it is stable.
    """
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1).")
    groups: "OrderedDict[str, list[DatasetExample]]" = OrderedDict()
    for example in examples:
        groups.setdefault(example.dataset, []).append(example)
    rng = random.Random(seed)
    calibration: list[DatasetExample] = []
    test: list[DatasetExample] = []
    for name in sorted(groups):
        group = list(groups[name])
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            # A single example cannot be in both splits; put it in calibration.
            calibration.extend(group)
            continue
        n_cal = int(round(n * calibration_fraction))
        n_cal = max(1, min(n - 1, n_cal))
        calibration.extend(group[:n_cal])
        test.extend(group[n_cal:])
    calibration.sort(key=lambda ex: (ex.dataset, ex.id))
    test.sort(key=lambda ex: (ex.dataset, ex.id))
    return calibration, test
