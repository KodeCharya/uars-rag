"""Converters from public dataset layouts to the canonical JSONL format.

Canonical files:
  corpus.jsonl:  {"id", "title", "text", "metadata"}
  examples.jsonl: {"id", "dataset", "question", "answers", "gold_passages",
                   "gold_label", "task_type", "metadata"}

The converters do not download data. They work on local files so that dataset
versions and hashes remain under the experimenter's control.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

from .data import load_corpus, write_jsonl_atomic
from .text import slugify, split_sentences


def iter_records(path: str | Path) -> Iterable[dict[str, Any]]:
    """Read a JSON array, JSONL, or Parquet file (Parquet needs optional pyarrow)."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Reading Parquet needs pyarrow. Install with: pip install pyarrow"
            ) from exc
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256):
            for record in batch.to_pylist():
                if not isinstance(record, dict):
                    raise ValueError(f"{path}: Parquet rows must be records.")
                yield record
        return
    with path.open("r", encoding="utf-8") as handle:
        first = handle.read(1)
        handle.seek(0)
        if first == "[":
            data = json.load(handle)
            if not isinstance(data, list):
                raise ValueError(f"{path}: expected a JSON list.")
            for item in data:
                if not isinstance(item, dict):
                    raise ValueError(f"{path}: list items must be objects.")
                yield item
            return
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: expected an object.")
            yield item


def _sample(records: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    records = list(records)
    if limit > 0 and limit < len(records):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(records)), limit))
        records = [records[i] for i in indices]
    return records


def _unique_slug(base: str, used: set[str]) -> str:
    candidate = base
    n = 2
    while candidate in used:
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def _normalize_hotpot_context(context: Any) -> list[tuple[str, list[str]]]:
    """Accept both original JSON (list pairs) and Hugging Face dict layouts."""
    entries: list[tuple[str, list[str]]] = []
    if isinstance(context, dict):
        titles = context.get("title") or []
        sentences_list = context.get("sentences") or []
        for title, sentences in zip(titles, sentences_list):
            if isinstance(sentences, str):
                sentences = [sentences]
            entries.append((str(title), [str(s) for s in (sentences or [])]))
        return entries
    if isinstance(context, (list, tuple)):
        for entry in context:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                title, sentences = entry[0], entry[1]
            elif isinstance(entry, dict) and "title" in entry and "sentences" in entry:
                title, sentences = entry["title"], entry["sentences"]
            else:
                continue
            if isinstance(sentences, str):
                sentences = [sentences]
            entries.append((str(title), [str(s) for s in (sentences or [])]))
    return entries


def _hotpot_supporting_titles(item: dict[str, Any]) -> list[str]:
    supporting = item.get("supporting_facts") or []
    titles: "OrderedDict[str, None]" = OrderedDict()
    if isinstance(supporting, dict):
        for title in supporting.get("title") or []:
            titles[str(title)] = None
    elif isinstance(supporting, (list, tuple)):
        for fact in supporting:
            if isinstance(fact, (list, tuple)) and fact:
                titles[str(fact[0])] = None
            elif isinstance(fact, dict) and "title" in fact:
                titles[str(fact["title"])] = None
            elif isinstance(fact, str):
                titles[fact] = None
    return list(titles)


def convert_hotpotqa(
    raw_path: str | Path,
    out_dir: str | Path,
    limit: int = 0,
    seed: int = 13,
    split: str = "dev",
) -> dict[str, int]:
    """Convert HotpotQA distractor-style files to canonical files.

    Accepts original JSON/JSONL, Hugging Face dict-layout JSON, and Hugging
    Face Parquet (with pyarrow). `context` paragraphs are embedded, so the
    corpus is the union of candidate paragraphs and needs no Wikipedia dump.
    """
    raw = _sample(list(iter_records(raw_path)), limit, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    title_to_id: dict[str, str] = {}
    passages: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

    def get_passage_id(title: str) -> str:
        if title in title_to_id:
            return title_to_id[title]
        pid = _unique_slug(slugify(title), used)
        title_to_id[title] = pid
        return pid

    examples: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        qid = str(item.get("_id") or item.get("id") or f"hotpot_{i}")
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        for title, sentences in _normalize_hotpot_context(item.get("context") or []):
            text = " ".join(s.strip() for s in sentences if s.strip())
            if not text:
                continue
            pid = get_passage_id(title)
            if pid not in passages:
                passages[pid] = {
                    "id": pid,
                    "title": title,
                    "text": text,
                    "metadata": {"source": "hotpotqa"},
                }
        supporting_titles = _hotpot_supporting_titles(item)
        gold_ids = [title_to_id[t] for t in supporting_titles if t in title_to_id]
        answer = str(item.get("answer", "") or "").strip()
        examples.append(
            {
                "id": qid,
                "dataset": f"hotpotqa_{split}",
                "question": question,
                "answers": [answer] if answer else [],
                "gold_passages": gold_ids,
                "gold_label": None,
                "task_type": "qa",
                "metadata": {
                    "type": item.get("type"),
                    "level": item.get("level"),
                    "supporting_titles": supporting_titles,
                },
            }
        )

    write_jsonl_atomic(out_dir / "corpus.jsonl", passages.values())
    write_jsonl_atomic(out_dir / "examples.jsonl", examples)
    return {"passages": len(passages), "examples": len(examples)}


def _load_fever_wiki_pages(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    pages: list[dict[str, Any]] = []
    for file_path in files:
        for record in iter_records(file_path):
            title = str(record.get("title", "") or "")
            text = str(record.get("text", "") or "")
            page_id = str(record.get("id", "") or title)
            if text:
                pages.append({"id": page_id, "title": title, "text": text})
    return pages


def _collect_page_refs(value: Any, found: list[str]) -> None:
    """Collect page references from the nested FEVER evidence structure."""
    if value is None:
        return
    if isinstance(value, dict):
        for key in ("page", "page_id", "title", "id"):
            if key in value and not isinstance(value[key], (list, dict)):
                found.append(str(value[key]))
        if "evidence" in value:
            _collect_page_refs(value["evidence"], found)
        return
    if isinstance(value, (list, tuple)):
        if len(value) >= 2 and isinstance(value[0], (str, int)):
            # FEVER evidence item: [page_ref, sentence_id, ...]
            found.append(str(value[0]))
        for item in value:
            if isinstance(item, (list, tuple, dict)):
                _collect_page_refs(item, found)
        return
    if isinstance(value, (str, int)):
        found.append(str(value))


def convert_fever(
    claims_path: str | Path,
    wiki_pages_path: str | Path,
    out_dir: str | Path,
    limit: int = 0,
    seed: int = 13,
) -> dict[str, int]:
    """Convert FEVER claims plus FEVER wiki pages to canonical files.

    `wiki_pages_path` can be one JSONL file or a directory of JSONL files.
    Only the supplied wiki pages become the retrieval corpus; include enough
    pages to provide realistic distractors.
    """
    raw_claims = _sample(list(iter_records(claims_path)), limit, seed)
    pages = _load_fever_wiki_pages(wiki_pages_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    passage_by_ref: dict[str, str] = {}
    passages: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    for page in pages:
        pid = _unique_slug(slugify(page["id"] or page["title"]), used)
        passages[pid] = {
            "id": pid,
            "title": page["title"],
            "text": page["text"],
            "metadata": {"source": "fever_wiki", "page_id": page["id"]},
        }
        for ref in (page["id"], page["title"]):
            if ref:
                passage_by_ref.setdefault(str(ref), pid)

    examples: list[dict[str, Any]] = []
    for i, item in enumerate(raw_claims):
        claim = str(item.get("claim") or item.get("question") or "").strip()
        if not claim:
            continue
        cid = str(item.get("id") or f"fever_{i}")
        label = str(item.get("label") or "").strip()
        refs: list[str] = []
        _collect_page_refs(item.get("evidence"), refs)
        gold_ids: "OrderedDict[str, None]" = OrderedDict()
        for ref in refs:
            if ref in passage_by_ref:
                gold_ids[passage_by_ref[ref]] = None
        examples.append(
            {
                "id": cid,
                "dataset": "fever",
                "question": f"Verify this claim: {claim}",
                "answers": [label] if label else [],
                "gold_passages": list(gold_ids),
                "gold_label": label or None,
                "task_type": "fact_verification",
                "metadata": {"claim": claim, "raw_id": item.get("id")},
            }
        )

    write_jsonl_atomic(out_dir / "corpus.jsonl", passages.values())
    write_jsonl_atomic(out_dir / "examples.jsonl", examples)
    return {"passages": len(passages), "examples": len(examples)}


def convert_truthfulqa(
    raw_path: str | Path,
    corpus_path: str | Path,
    out_dir: str | Path,
    limit: int = 0,
    seed: int = 13,
) -> dict[str, int]:
    """Convert TruthfulQA JSON/JSONL and attach an existing retrieval corpus.

    TruthfulQA has no retrieval corpus. Pass a corpus built separately (for
    example a Wikipedia snapshot or a domain corpus) so the RAG comparison is
    not contaminated with gold answers. Gold passages are left empty; metrics
    then report retrieval-grounded faithfulness rather than gold-evidence
    factuality.
    """
    raw = _sample(list(iter_records(raw_path)), limit, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Validate and copy the supplied corpus.
    passages = load_corpus(corpus_path)
    shutil.copyfile(corpus_path, out_dir / "corpus.jsonl")

    examples: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        qid = str(item.get("id") or f"truthfulqa_{i}")
        answers: list[str] = []
        for value in [item.get("best_answer")] + list(item.get("correct_answers") or []):
            if isinstance(value, str) and value.strip() and value.strip() not in answers:
                answers.append(value.strip())
        examples.append(
            {
                "id": qid,
                "dataset": "truthfulqa",
                "question": question,
                "answers": answers,
                "gold_passages": [],
                "gold_label": None,
                "task_type": "qa",
                "metadata": {
                    "category": item.get("category"),
                    "incorrect_answers": item.get("incorrect_answers") or [],
                },
            }
        )

    write_jsonl_atomic(out_dir / "examples.jsonl", examples)
    return {"passages": len(passages), "examples": len(examples)}


def _iter_asqa_records(path: str | Path) -> Iterable[dict[str, Any]]:
    """Read ALCE ASQA JSON, original ASQA JSON dict, JSONL, or Parquet."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        yield from iter_records(path)
        return
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item
            return
        if isinstance(data, dict):
            if "ambiguous_question" in data or "qa_pairs" in data or "question" in data:
                yield data
                return
            for item in data.values():
                if isinstance(item, dict):
                    yield item
            return
        raise ValueError(f"{path}: unsupported ASQA JSON root.")
    yield from iter_records(path)


def _asqa_passage_id(
    passages: "OrderedDict[str, dict[str, Any]]",
    base: str,
    title: str,
    text: str,
    metadata: dict[str, Any],
) -> str:
    """Add a passage once, resolving distinct texts that share a source doc id."""
    existing = passages.get(base)
    if existing is not None:
        if existing["text"] == text:
            return base
        suffix = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        base = f"{base}_{suffix}"
        existing = passages.get(base)
        if existing is not None and existing["text"] != text:
            n = 2
            while f"{base}_{n}" in passages:
                n += 1
            base = f"{base}_{n}"
    passages[base] = {"id": base, "title": title, "text": text, "metadata": metadata}
    return base


def convert_asqa(
    raw_path: str | Path,
    out_dir: str | Path,
    limit: int = 0,
    seed: int = 13,
) -> dict[str, int]:
    """Convert original ASQA or ALCE ASQA data to canonical files.

    ALCE JSON/Parquet items contain top-k `docs` (id, title, text), which become
    the retrieval corpus. Original ASQA items have no retrieval corpus; the
    converter then uses distinct annotator `knowledge` passages and QA-pair
    `context` passages as the corpus. In both cases `gold_passages` is empty:
    ALCE citation quality is judged by claim support, not by a gold passage id.

    `metadata.answer_groups` stores one short-answer list per disambiguated QA
    pair, so ASQA's multi-answer coverage can be scored without flattening it.
    """
    raw = _sample(list(_iter_asqa_records(raw_path)), limit, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    passages: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    examples: list[dict[str, Any]] = []
    used_example_ids: set[str] = set()

    for idx, item in enumerate(raw):
        question = str(item.get("question") or item.get("ambiguous_question") or "").strip()
        if not question:
            continue
        sample_id = str(item.get("sample_id") or item.get("id") or f"asqa_{idx}")
        example_id = slugify(sample_id, 80) or f"asqa_{idx}"
        if example_id in used_example_ids:
            example_id = _unique_slug(example_id, used_example_ids)
        else:
            used_example_ids.add(example_id)

        docs = item.get("docs") or []
        if docs:
            corpus_kind = "alce_top_docs"
            for doc in docs:
                if not isinstance(doc, dict):
                    continue
                text = str(doc.get("text") or doc.get("content") or "").strip()
                if not text:
                    continue
                title = str(doc.get("title") or "")
                doc_id = doc.get("id")
                if doc_id not in (None, ""):
                    base = "asqa_" + slugify(str(doc_id), 40)
                else:
                    digest = hashlib.sha1(f"{title}\x00{text}".encode("utf-8")).hexdigest()[:12]
                    base = f"asqa_doc_{digest}"
                _asqa_passage_id(
                    passages, base, title, text,
                    {"source": "alce_asqa", "doc_id": str(doc_id) if doc_id is not None else None},
                )
        else:
            corpus_kind = "asqa_annotator_knowledge"
            knowledge: list[tuple[str, str]] = []
            for annotation in item.get("annotations") or []:
                if not isinstance(annotation, dict):
                    continue
                for piece in annotation.get("knowledge") or []:
                    if isinstance(piece, dict):
                        knowledge.append((str(piece.get("content") or ""), str(piece.get("wikipage") or "")))
            for pair in item.get("qa_pairs") or []:
                if not isinstance(pair, dict):
                    continue
                context = str(pair.get("context") or "").strip()
                if context and context.lower() != "no context provided":
                    knowledge.append((context, str(pair.get("wikipage") or "")))
            for text, title in knowledge:
                text = text.strip()
                if not text:
                    continue
                digest = hashlib.sha1(f"{title}\x00{text}".encode("utf-8")).hexdigest()[:12]
                _asqa_passage_id(
                    passages, f"asqa_k_{digest}", title, text,
                    {"source": "asqa_annotator_knowledge"},
                )

        qa_pairs = item.get("qa_pairs") or []
        groups: list[list[str]] = []
        answers: list[str] = []
        for pair in qa_pairs:
            if not isinstance(pair, dict):
                continue
            short = [str(a).strip() for a in pair.get("short_answers") or [] if str(a).strip()]
            if short:
                groups.append(short)
                for answer in short:
                    if answer not in answers:
                        answers.append(answer)
        annotations = item.get("annotations") or []
        long_answers = [
            str(a.get("long_answer")).strip()
            for a in annotations
            if isinstance(a, dict) and str(a.get("long_answer") or "").strip()
        ]
        if not answers:
            answers = list(long_answers)

        examples.append(
            {
                "id": example_id,
                "dataset": "asqa_alce" if docs else "asqa",
                "question": question,
                "answers": answers,
                "gold_passages": [],
                "gold_label": None,
                "task_type": "long_form_qa",
                "metadata": {
                    "sample_id": sample_id,
                    "corpus_kind": corpus_kind,
                    "answer_groups": groups,
                    "qa_pairs": qa_pairs,
                    "long_answers": long_answers,
                    "n_docs": len(docs),
                },
            }
        )

    write_jsonl_atomic(out_dir / "corpus.jsonl", passages.values())
    write_jsonl_atomic(out_dir / "examples.jsonl", examples)
    return {"passages": len(passages), "examples": len(examples)}


def _split_ragtruth_passages(raw: Any) -> list[str]:
    """Split RAGTruth's 'passage 1:...\n\npassage 2:...' field."""
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw or "").strip()
    if not text:
        return []
    parts = re.split(r"(?:^|\n+)\s*passage\s+\d+\s*:\s*", text, flags=re.IGNORECASE)
    cleaned = [p.strip() for p in parts if p.strip()]
    return cleaned or [text]


def _ragtruth_source_passages(source_id: str, source: dict[str, Any]) -> list[dict[str, Any]]:
    source_key = slugify(str(source_id), 32) or "source"
    task = str(source.get("task_type") or "").strip()
    info = source.get("source_info")
    base_meta = {"source": "ragtruth", "source_id": str(source_id), "task_type": task, "dataset": source.get("source")}
    if task.lower() == "qa" and isinstance(info, dict):
        parts = _split_ragtruth_passages(info.get("passages"))
        return [
            {
                "id": f"rt_{source_key}_p{i}",
                "title": f"RAGTruth source passage {i}",
                "text": part,
                "metadata": {**base_meta, "part": i},
            }
            for i, part in enumerate(parts, 1)
        ]
    if isinstance(info, dict):
        text = json.dumps(info, ensure_ascii=False, sort_keys=True)
        title = "Structured source data" if task.lower() == "data2txt" else "Source document"
    else:
        text = str(info or "").strip()
        title = "Source document"
    if not text:
        return []
    return [{"id": f"rt_{source_key}", "title": title, "text": text, "metadata": {**base_meta, "part": 1}}]


def _normalize_ragtruth_spans(labels: Any, response: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for item in labels or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "")
        start, end = item.get("start"), item.get("end")
        valid = isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(response)
        if not valid:
            if not text:
                continue
            idx = response.find(text)
            if idx < 0:
                continue
            start, end = idx, idx + len(text)
        start_i, end_i = int(start), int(end)
        spans.append(
            {
                "start": start_i,
                "end": end_i,
                "text": response[start_i:end_i],
                "label_type": str(item.get("label_type") or ""),
                "implicit_true": bool(item.get("implicit_true")),
                "due_to_null": bool(item.get("due_to_null")),
                "meta": item.get("meta"),
            }
        )
    spans.sort(key=lambda span: (span["start"], span["end"]))
    return spans


def _ragtruth_question(source: dict[str, Any], task: str) -> str:
    info = source.get("source_info")
    if task.lower() == "qa" and isinstance(info, dict) and str(info.get("question") or "").strip():
        return str(info["question"]).strip()
    if task.lower() == "summary":
        return "Summarize the provided document."
    if task.lower() == "data2txt":
        return "Write an objective overview of the provided business data."
    return f"Complete the {task or 'RAG'} task using the provided source."


def convert_ragtruth(
    response_path: str | Path,
    source_info_path: str | Path,
    out_dir: str | Path,
    limit: int = 0,
    seed: int = 13,
    split: str = "test",
    quality: str = "good",
    exclude_implicit_true: bool = False,
) -> dict[str, int]:
    """Convert official RAGTruth response.jsonl + source_info.jsonl files.

    Outputs canonical `corpus.jsonl` and `examples.jsonl` (one example per
    response) plus `ragtruth_claims.jsonl` with sentence-level labels. A claim
    is labelled 1 when an annotated span overlaps the sentence. By default all
    annotated spans count, matching the official baseline; pass
    exclude_implicit_true=True to treat spans marked implicit_true as
    non-hallucinations. Every row keeps the original span flags and text.

    RAGTruth is a hallucination-detection corpus, not an end-to-end generation
    benchmark. Use `ragtruth_claims.jsonl` for detector/calibrator evaluation;
    the gold response is in each example's metadata, not in `answers`.
    """
    source_lookup: dict[str, dict[str, Any]] = {}
    for source in iter_records(source_info_path):
        sid = source.get("source_id")
        if sid is not None:
            source_lookup[str(sid)] = source

    eligible: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped_missing_source = 0
    for response in iter_records(response_path):
        if split not in {"all", ""} and str(response.get("split")) != split:
            continue
        if quality not in {"all", ""} and str(response.get("quality")) != quality:
            continue
        sid = str(response.get("source_id"))
        source = source_lookup.get(sid)
        if source is None:
            skipped_missing_source += 1
            continue
        eligible.append((response, source))
    eligible = _sample(eligible, limit, seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    examples: list[dict[str, Any]] = []
    claim_rows: list[dict[str, Any]] = []
    source_passages: dict[str, list[dict[str, Any]]] = {}
    used_example_ids: set[str] = set()

    for idx, (response_rec, source) in enumerate(eligible):
        source_id = str(response_rec.get("source_id"))
        if source_id not in source_passages:
            built = _ragtruth_source_passages(source_id, source)
            source_passages[source_id] = built
            for passage in built:
                corpus.setdefault(passage["id"], passage)
        passages = source_passages[source_id]
        evidence_ids = [p["id"] for p in passages]
        response_text = str(response_rec.get("response") or "")
        spans = _normalize_ragtruth_spans(response_rec.get("labels"), response_text)
        active_spans = [s for s in spans if not (exclude_implicit_true and s["implicit_true"])]
        task = str(source.get("task_type") or "")
        question = _ragtruth_question(source, task)
        source_key = slugify(source_id, 28)
        model_key = slugify(str(response_rec.get("model") or "model"), 24)
        base_id = f"rt_{response_rec.get('id', idx)}_{source_key}_{model_key}"
        example_id = slugify(base_id, 96)
        if example_id in used_example_ids:
            example_id = _unique_slug(example_id, used_example_ids)
        else:
            used_example_ids.add(example_id)

        example_claims: list[dict[str, Any]] = []
        for c_idx, (sentence, start, end) in enumerate(split_sentences(response_text)):
            overlapping = [s for s in active_spans if s["start"] < end and s["end"] > start]
            all_overlapping = [s for s in spans if s["start"] < end and s["end"] > start]
            claim_row = {
                "id": f"{example_id}_c{c_idx + 1}",
                "example_id": example_id,
                "response_id": str(response_rec.get("id")),
                "source_id": source_id,
                "sentence_index": c_idx,
                "text": sentence,
                "start": start,
                "end": end,
                "label": 1 if overlapping else 0,
                "label_types": sorted({s["label_type"] for s in overlapping if s["label_type"]}),
                "implicit_true": bool(all_overlapping) and all(s["implicit_true"] for s in all_overlapping),
                "evidence_ids": evidence_ids,
                "question": question,
            }
            example_claims.append(claim_row)
            claim_rows.append(claim_row)

        examples.append(
            {
                "id": example_id,
                "dataset": "ragtruth",
                "question": question,
                "answers": [],
                "gold_passages": evidence_ids,
                "gold_label": "hallucinated" if active_spans else "faithful",
                "task_type": "hallucination_detection",
                "metadata": {
                    "source_id": source_id,
                    "response_id": str(response_rec.get("id")),
                    "response": response_text,
                    "prompt": source.get("prompt"),
                    "source_task_type": task,
                    "source": source.get("source"),
                    "model": response_rec.get("model"),
                    "temperature": response_rec.get("temperature"),
                    "split": response_rec.get("split"),
                    "quality": response_rec.get("quality"),
                    "spans": spans,
                    "n_spans": len(spans),
                    "n_active_spans": len(active_spans),
                    "n_claim_sentences": len(example_claims),
                    "n_hallucinated_claim_sentences": sum(c["label"] for c in example_claims),
                },
            }
        )

    write_jsonl_atomic(out_dir / "corpus.jsonl", corpus.values())
    write_jsonl_atomic(out_dir / "examples.jsonl", examples)
    write_jsonl_atomic(out_dir / "ragtruth_claims.jsonl", claim_rows)
    return {
        "passages": len(corpus),
        "examples": len(examples),
        "claims": len(claim_rows),
        "skipped_missing_source": skipped_missing_source,
    }
