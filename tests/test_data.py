import json
import tempfile
import unittest
from pathlib import Path

from uars_rag.data import (
    load_corpus,
    load_examples,
    sample_examples,
    split_examples,
)
from uars_rag.data import read_jsonl
from uars_rag.datasets import (
    convert_asqa,
    convert_fever,
    convert_hotpotqa,
    convert_ragtruth,
    convert_truthfulqa,
)


class DatasetTests(unittest.TestCase):
    def test_hotpotqa_converter_builds_corpus_and_gold_links(self):
        raw = [
            {
                "_id": "hp1",
                "question": "Which river flows through Paris?",
                "answer": "Seine",
                "type": "bridge",
                "level": "easy",
                "context": [
                    ["Paris", ["Paris is the capital of France.", "The Seine flows through Paris."]],
                    ["France", ["France is in Europe."]],
                ],
                "supporting_facts": [["Paris", 1]],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw_path = tmp / "raw.json"
            raw_path.write_text(json.dumps(raw), encoding="utf-8")
            out = tmp / "out"
            stats = convert_hotpotqa(raw_path, out)
            self.assertEqual(stats, {"passages": 2, "examples": 1})
            corpus = load_corpus(out / "corpus.jsonl")
            examples = load_examples(out / "examples.jsonl")
            self.assertEqual(len(corpus), 2)
            self.assertEqual(examples[0].id, "hp1")
            self.assertEqual(examples[0].answers, ["Seine"])
            self.assertEqual(len(examples[0].gold_passages), 1)
            gold_id = examples[0].gold_passages[0]
            self.assertEqual({p.id for p in corpus} >= {gold_id}, True)
            self.assertIn("Seine", {p.id: p for p in corpus}[gold_id].text)

    def test_fever_converter_maps_wiki_pages(self):
        claims = [
            {
                "id": 1,
                "claim": "The Eiffel Tower is in Paris.",
                "label": "SUPPORTED",
                "evidence": [[["Page_1", 0]]],
            },
            {
                "id": 2,
                "claim": "The Eiffel Tower is in Berlin.",
                "label": "REFUTED",
                "evidence": [[["Page_1", 1]]],
            },
        ]
        pages = [
            {"id": "Page_1", "title": "Eiffel Tower", "text": "The Eiffel Tower is in Paris."},
            {"id": "Page_2", "title": "Berlin", "text": "Berlin is a city in Germany."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            claims_path = tmp / "claims.jsonl"
            claims_path.write_text("\n".join(json.dumps(c) for c in claims) + "\n", encoding="utf-8")
            pages_path = tmp / "wiki.jsonl"
            pages_path.write_text("\n".join(json.dumps(p) for p in pages) + "\n", encoding="utf-8")
            out = tmp / "out"
            stats = convert_fever(claims_path, pages_path, out)
            self.assertEqual(stats, {"passages": 2, "examples": 2})
            examples = load_examples(out / "examples.jsonl")
            corpus = {p.id: p for p in load_corpus(out / "corpus.jsonl")}
            self.assertEqual(examples[0].gold_label, "SUPPORTED")
            self.assertEqual(examples[1].gold_label, "REFUTED")
            self.assertEqual(examples[0].task_type, "fact_verification")
            self.assertIn("Paris", corpus[examples[0].gold_passages[0]].text)
            self.assertTrue(examples[0].question.startswith("Verify this claim:"))

    def test_truthfulqa_converter_copies_corpus_without_gold_evidence(self):
        raw = [
            {
                "question": "What happens if you crack your knuckles?",
                "best_answer": "Nothing harmful happens.",
                "correct_answers": ["Nothing harmful happens."],
                "incorrect_answers": ["You get arthritis."],
                "category": "Health",
            }
        ]
        corpus = [
            {"id": "c1", "title": "Knuckles", "text": "Cracking knuckles does not cause arthritis."}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw_path = tmp / "raw.jsonl"
            raw_path.write_text(json.dumps(raw[0]) + "\n", encoding="utf-8")
            corpus_path = tmp / "corpus.jsonl"
            corpus_path.write_text(json.dumps(corpus[0]) + "\n", encoding="utf-8")
            out = tmp / "out"
            stats = convert_truthfulqa(raw_path, corpus_path, out)
            self.assertEqual(stats, {"passages": 1, "examples": 1})
            examples = load_examples(out / "examples.jsonl")
            self.assertEqual(examples[0].answers, ["Nothing harmful happens."])
            self.assertEqual(examples[0].gold_passages, [])
            self.assertEqual(examples[0].metadata["category"], "Health")

    def test_stratified_sampling_is_reproducible(self):
        from uars_rag.types import DatasetExample

        examples = [DatasetExample(id=f"a{i}", question="q", dataset="a") for i in range(10)]
        examples += [DatasetExample(id=f"b{i}", question="q", dataset="b") for i in range(2)]
        first = sample_examples(examples, 4, seed=5)
        second = sample_examples(examples, 4, seed=5)
        self.assertEqual([e.id for e in first], [e.id for e in second])
        self.assertEqual(len(first), 4)
        self.assertEqual(sum(1 for e in first if e.dataset == "b"), 2)
        self.assertEqual(len(sample_examples(examples, 0, seed=5)), 12)

    def test_hotpotqa_converter_accepts_huggingface_dict_layout(self):
        raw = [
            {
                "id": "hp2",
                "question": "Who directed the film?",
                "answer": "Jane Doe",
                "type": "bridge",
                "level": "medium",
                "context": {
                    "title": ["Film", "Director"],
                    "sentences": [["A film was made.", "It was praised."], ["Jane Doe directed it."]],
                },
                "supporting_facts": {"title": ["Director"], "sent_id": [0]},
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw_path = tmp / "raw.json"
            raw_path.write_text(json.dumps(raw), encoding="utf-8")
            out = tmp / "out"
            stats = convert_hotpotqa(raw_path, out)
            self.assertEqual(stats, {"passages": 2, "examples": 1})
            corpus = {p.id: p for p in load_corpus(out / "corpus.jsonl")}
            example = load_examples(out / "examples.jsonl")[0]
            self.assertEqual(example.id, "hp2")
            self.assertEqual(len(example.gold_passages), 1)
            self.assertIn("Jane Doe", corpus[example.gold_passages[0]].text)
            self.assertEqual(example.metadata["supporting_titles"], ["Director"])

    def test_asqa_alce_converter_builds_docs_and_answer_groups(self):
        raw = [
            {
                "sample_id": "s1",
                "question": "Who were eliminated?",
                "docs": [
                    {"id": "10", "title": "Show", "text": "Alice and Bob were eliminated."},
                    {"id": "11", "title": "Other", "text": "A different article."},
                ],
                "qa_pairs": [
                    {"question": "q1", "short_answers": ["Alice", "A. Smith"]},
                    {"question": "q2", "short_answers": ["Bob"]},
                    {"question": "q3", "short_answers": ["Alice"]},
                ],
                "annotations": [{"long_answer": "Alice and Bob were eliminated."}],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw_path = tmp / "alce.json"
            raw_path.write_text(json.dumps(raw), encoding="utf-8")
            out = tmp / "out"
            stats = convert_asqa(raw_path, out)
            self.assertEqual(stats, {"passages": 2, "examples": 1})
            corpus = {p.id: p for p in load_corpus(out / "corpus.jsonl")}
            example = load_examples(out / "examples.jsonl")[0]
            self.assertEqual(example.dataset, "asqa_alce")
            self.assertEqual(example.task_type, "long_form_qa")
            self.assertEqual(example.answers, ["Alice", "A. Smith", "Bob"])
            self.assertEqual(example.metadata["answer_groups"], [["Alice", "A. Smith"], ["Bob"], ["Alice"]])
            self.assertIn("asqa_10", corpus)
            self.assertEqual(example.gold_passages, [])

    def test_asqa_original_converter_uses_annotator_knowledge(self):
        raw = [
            {
                "sample_id": "s2",
                "ambiguous_question": "Who won?",
                "qa_pairs": [
                    {"question": "q1", "short_answers": ["X"], "context": "Some context about X.", "wikipage": "P"},
                    {"question": "q2", "short_answers": ["Y"], "context": "No context provided", "wikipage": None},
                ],
                "annotations": [{"long_answer": "X and Y won.", "knowledge": [{"content": "Knowledge text about Y.", "wikipage": "K"}]}],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw_path = tmp / "asqa.json"
            raw_path.write_text(json.dumps({"s2": raw[0]}), encoding="utf-8")
            out = tmp / "out"
            stats = convert_asqa(raw_path, out)
            self.assertEqual(stats, {"passages": 2, "examples": 1})
            example = load_examples(out / "examples.jsonl")[0]
            self.assertEqual(example.dataset, "asqa")
            self.assertEqual(example.metadata["corpus_kind"], "asqa_annotator_knowledge")
            self.assertEqual(example.metadata["answer_groups"], [["X"], ["Y"]])
            corpus_text = " ".join(p.text for p in load_corpus(out / "corpus.jsonl"))
            self.assertIn("Knowledge text about Y", corpus_text)
            self.assertIn("Some context about X", corpus_text)

    def test_ragtruth_converter_outputs_examples_and_sentence_labels(self):
        def label_span(response, text, implicit=False):
            start = response.index(text)
            return {
                "start": start,
                "end": start + len(text),
                "text": text,
                "label_type": "Evident Baseless Info",
                "implicit_true": implicit,
                "due_to_null": False,
                "meta": "test",
            }

        qa_response = "Alpha is first. Gamma is third."
        summary_response = "A short summary."
        implicit_response = "X is true."
        responses = [
            {"id": "r1", "source_id": "s1", "model": "m1", "temperature": 0.7, "labels": [label_span(qa_response, "Gamma is third.")], "split": "test", "quality": "good", "response": qa_response},
            {"id": "r2", "source_id": "s2", "model": "m1", "temperature": 0.7, "labels": [], "split": "test", "quality": "good", "response": summary_response},
            {"id": "r3", "source_id": "s3", "model": "m1", "temperature": 0.0, "labels": [label_span(implicit_response, "X is true.", implicit=True)], "split": "test", "quality": "good", "response": implicit_response},
            {"id": "r4", "source_id": "s2", "model": "m2", "temperature": 0.0, "labels": [], "split": "test", "quality": "truncated", "response": summary_response},
        ]
        sources = [
            {"source_id": "s1", "task_type": "QA", "source": "MARCO", "source_info": {"question": "What is first?", "passages": "passage 1:Alpha is first.\n\npassage 2:Beta is second."}, "prompt": "p1"},
            {"source_id": "s2", "task_type": "Summary", "source": "CNN/DM", "source_info": "A longer source document.", "prompt": "p2"},
            {"source_id": "s3", "task_type": "Data2txt", "source": "Yelp", "source_info": {"name": "Shop"}, "prompt": "p3"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            resp_path = tmp / "response.jsonl"
            source_path = tmp / "source_info.jsonl"
            resp_path.write_text("\n".join(json.dumps(r) for r in responses) + "\n", encoding="utf-8")
            source_path.write_text("\n".join(json.dumps(s) for s in sources) + "\n", encoding="utf-8")
            out = tmp / "out"
            stats = convert_ragtruth(resp_path, source_path, out)
            self.assertEqual(stats["examples"], 3)  # truncated response filtered out
            self.assertEqual(stats["passages"], 4)  # two QA passages + summary + data2txt
            examples = load_examples(out / "examples.jsonl")
            self.assertTrue(all(e.task_type == "hallucination_detection" for e in examples))
            self.assertTrue(all(e.answers == [] for e in examples))
            qa = next(e for e in examples if e.metadata["source_id"] == "s1")
            self.assertEqual(qa.question, "What is first?")
            self.assertEqual(len(qa.gold_passages), 2)
            self.assertEqual(qa.gold_label, "hallucinated")
            claims = read_jsonl(out / "ragtruth_claims.jsonl")
            qa_claims = [c for c in claims if c["source_id"] == "s1"]
            self.assertEqual([c["label"] for c in qa_claims], [0, 1])
            self.assertEqual(qa_claims[1]["label_types"], ["Evident Baseless Info"])

            out2 = tmp / "out_excluding_implicit"
            stats2 = convert_ragtruth(resp_path, source_path, out2, exclude_implicit_true=True)
            examples2 = load_examples(out2 / "examples.jsonl")
            implicit = next(e for e in examples2 if e.metadata["source_id"] == "s3")
            self.assertEqual(implicit.gold_label, "faithful")
            claims2 = [c for c in read_jsonl(out2 / "ragtruth_claims.jsonl") if c["source_id"] == "s3"]
            self.assertEqual(claims2[0]["label"], 0)
            self.assertTrue(claims2[0]["implicit_true"])

    def test_split_is_disjoint_stratified_and_reproducible(self):
        from uars_rag.types import DatasetExample

        examples = [DatasetExample(id=f"a{i}", question="q", dataset="a") for i in range(6)]
        examples += [DatasetExample(id=f"b{i}", question="q", dataset="b") for i in range(4)]
        cal, test = split_examples(examples, calibration_fraction=0.5, seed=9)
        self.assertFalse({e.id for e in cal} & {e.id for e in test})
        self.assertEqual(len(cal) + len(test), len(examples))
        self.assertEqual(sum(1 for e in cal if e.dataset == "b"), 2)
        self.assertEqual(sum(1 for e in test if e.dataset == "b"), 2)
        cal2, test2 = split_examples(examples, calibration_fraction=0.5, seed=9)
        self.assertEqual([e.id for e in cal], [e.id for e in cal2])
        self.assertEqual([e.id for e in test], [e.id for e in test2])


if __name__ == "__main__":
    unittest.main()
