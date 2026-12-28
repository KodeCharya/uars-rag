import unittest

from uars_rag.claims import SentenceClaimDecomposer
from uars_rag.config import ControllerSettings, CostSettings, UncertaintySettings
from uars_rag.controller import ClaimController
from uars_rag.generation import Generator
from uars_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HashingEmbedder,
    HybridRetriever,
    LexicalReranker,
)
from uars_rag.systems import ConfigurableRAG, SinglePassRAG
from uars_rag.types import (
    ClaimDecomposition,
    DatasetExample,
    GenerationResult,
    Passage,
    RetrievalResult,
)
from uars_rag.uncertainty import ClaimAssessor, RiskModel
from uars_rag.verification import CachedVerifier, LexicalVerifier

EVIDENCE = Passage("e", "Paris is the capital of France.", "Paris")
DISTRACTOR = Passage("w", "The moon is made of cheese.", "Moon")


class ScriptedGenerator(Generator):
    def __init__(self, answer_text: str, rewrite_text: str):
        self.answer_text = answer_text
        self.rewrite_text = rewrite_text
        self.answer_calls = 0
        self.rewrite_calls = 0

    def answer(self, question, passages):
        self.answer_calls += 1
        return GenerationResult(self.answer_text, llm_calls=1, prompt_tokens=10, completion_tokens=5)

    def rewrite_claim(self, question, claim, passages):
        self.rewrite_calls += 1
        return GenerationResult(self.rewrite_text, llm_calls=1, prompt_tokens=8, completion_tokens=4)

    def describe(self):
        return "scripted"


class TwoStageRetriever:
    def __init__(self, first: list[Passage], later: list[Passage]):
        self.first = first
        self.later = later
        self.calls = 0

    def retrieve(self, query: str, k: int = 10) -> RetrievalResult:
        self.calls += 1
        passages = self.first if self.calls == 1 else self.later
        return RetrievalResult(
            query=query,
            passages=passages,
            scores=[1.0] * len(passages),
            calls=1,
            metadata={"stage": self.calls},
        )


def make_bundle():
    settings = UncertaintySettings(
        weights=[-0.5, 0.0, 1.4, 0.4, 1.0],
        tau_U=0.6,
        tau_S=0.7,
        tau_K=0.5,
        tau_P=0.15,
        alpha=1.0,
        evidence_per_claim=3,
        tau_abstain=0.25,
        confidence_aggregation="min",
    )
    controller_settings = ControllerSettings(
        max_rounds=1,
        max_retrieval_calls=2,
        max_llm_calls=10,
        token_budget=0,
        max_tries_per_claim=2,
        min_risk_reduction=0.02,
        min_benefit_per_cost=0.0,
        no_progress_patience=1,
        monotone_acceptance=True,
        enable_abstention=False,
    )
    controller = ClaimController(settings, controller_settings, CostSettings())
    assessor = ClaimAssessor(CachedVerifier(LexicalVerifier()), RiskModel(settings.weights), settings)
    return settings, controller, assessor


def configurable(name, retriever, generator, **flags):
    settings, controller, assessor = make_bundle()
    defaults = dict(
        name=name,
        retriever=retriever,
        generator=generator,
        decomposer=SentenceClaimDecomposer(),
        assessor=assessor,
        controller=controller,
        uncertainty=settings,
        cost_weights=CostSettings(),
        initial_k=2,
        claim_k=2,
        use_uncertainty=True,
        adaptive=True,
        cost_aware_stopping=True,
        monotone_acceptance=True,
        enable_abstention=False,
    )
    defaults.update(flags)
    return ConfigurableRAG(**defaults)


class SystemsTests(unittest.TestCase):
    def setUp(self):
        self.example = DatasetExample(
            id="q",
            question="What is the capital of France?",
            answers=["Paris"],
            gold_passages=["e"],
        )

    def test_naive_does_not_correct_wrong_answer(self):
        generator = ScriptedGenerator("The capital of France is Lyon.", "Paris is the capital of France [e].")
        retriever = TwoStageRetriever([EVIDENCE, DISTRACTOR], [EVIDENCE, DISTRACTOR])
        system = SinglePassRAG("naive_rag", retriever, generator, 2, SentenceClaimDecomposer())
        output = system.run(self.example)
        self.assertIn("Lyon", output.answer)
        self.assertEqual(output.edit_calls, 0)
        self.assertEqual(output.retrieval_calls, 1)
        self.assertEqual(output.claims[0].cited_ids, [])

    def test_verification_rag_corrects_unsupported_claim(self):
        generator = ScriptedGenerator("The capital of France is Lyon.", "Paris is the capital of France [e].")
        bm25 = BM25Retriever([EVIDENCE, DISTRACTOR])
        dense = DenseRetriever([EVIDENCE, DISTRACTOR], HashingEmbedder(128))
        hybrid = HybridRetriever([EVIDENCE, DISTRACTOR], bm25, dense, LexicalReranker(), candidate_k=4)
        system = configurable(
            "verification_rag",
            hybrid,
            generator,
            use_uncertainty=False,
            adaptive=False,
            cost_aware_stopping=False,
        )
        output = system.run(self.example)
        self.assertIn("Paris", output.answer)
        self.assertNotIn("Lyon", output.answer)
        self.assertEqual(output.edit_calls, 1)
        self.assertEqual(output.llm_calls, 2)
        self.assertEqual(output.prompt_tokens + output.completion_tokens, 27)
        self.assertEqual(output.claims[0].cited_ids, ["e"])
        self.assertIsNone(output.confidence)
        self.assertTrue(any(d.get("step") == "edit" and d.get("accepted") for d in output.decisions))

    def test_monotone_acceptance_rejects_non_improving_edit(self):
        generator = ScriptedGenerator("The capital of France is Lyon.", "The capital of France is Berlin.")
        retriever = TwoStageRetriever([EVIDENCE, DISTRACTOR], [EVIDENCE, DISTRACTOR])
        system = configurable(
            "verification_rag",
            retriever,
            generator,
            use_uncertainty=False,
            adaptive=False,
            cost_aware_stopping=False,
            initial_k=2,
        )
        output = system.run(self.example)
        self.assertIn("Lyon", output.answer)
        self.assertNotIn("Berlin", output.answer)
        self.assertEqual(output.edit_calls, 1)
        self.assertTrue(any(d.get("step") == "edit" and not d.get("accepted") for d in output.decisions))

    def test_uars_adaptive_retrieval_then_correction(self):
        generator = ScriptedGenerator("The capital of France is Lyon.", "Paris is the capital of France [e].")
        retriever = TwoStageRetriever([DISTRACTOR], [EVIDENCE])
        system = configurable(
            "uars_rag",
            retriever,
            generator,
            initial_k=1,
            claim_k=1,
            enable_abstention=False,
        )
        output = system.run(self.example)
        self.assertIn("Paris", output.answer)
        self.assertEqual(output.retrieval_calls, 2)
        self.assertEqual(output.edit_calls, 1)
        self.assertEqual(output.rounds, 1)
        self.assertEqual(output.initial_retrieved_ids, ["w"])
        self.assertEqual(output.retrieved_ids, ["w", "e"])
        self.assertIsNotNone(output.confidence)
        self.assertGreater(output.confidence, 0.0)
        self.assertTrue(any(d.get("step") == "retrieve" and d.get("new_ids") == ["e"] for d in output.decisions))

    def test_uncertainty_rag_reports_confidence_without_extra_retrieval(self):
        generator = ScriptedGenerator("The capital of France is Lyon.", "Paris is the capital of France [e].")
        retriever = TwoStageRetriever([EVIDENCE, DISTRACTOR], [EVIDENCE, DISTRACTOR])
        system = configurable(
            "uncertainty_rag",
            retriever,
            generator,
            use_uncertainty=True,
            adaptive=False,
            cost_aware_stopping=False,
        )
        output = system.run(self.example)
        self.assertEqual(output.retrieval_calls, 1)
        self.assertIn("Paris", output.answer)
        self.assertIsNotNone(output.confidence)
        self.assertTrue(all(c.confidence is not None for c in output.claims))


if __name__ == "__main__":
    unittest.main()
