import unittest

from uars_rag.claims import LLMClaimDecomposer, SentenceClaimDecomposer
from uars_rag.config import ControllerSettings, CostSettings, RetrievalSettings, UncertaintySettings
from uars_rag.controller import ClaimController
from uars_rag.generation import ExtractiveGenerator, LlamaCppGenerator
from uars_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HashingEmbedder,
    HybridRetriever,
    LexicalReranker,
)
from uars_rag.types import Claim, GenerationResult, Passage
from uars_rag.uncertainty import (
    ClaimAssessor,
    RiskModel,
    aggregate_confidence,
)
from uars_rag.verification import CachedVerifier, LexicalVerifier

EIFFEL = Passage("d1", "The Eiffel Tower is located in Paris, France. It was completed in 1889.", "Eiffel Tower")
PARIS = Passage("d2", "Paris is the capital of France. The Seine River flows through Paris.", "Paris")
WATER = Passage("d9", "Water boils at 100 degrees Celsius at sea level. It freezes at 0 degrees Celsius at sea level.", "Water")
BANANA = Passage("d20", "Bananas are yellow tropical fruits.", "Banana")


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.passages = [EIFFEL, PARIS, WATER, BANANA]
        self.settings = RetrievalSettings(embedder="hashing", reranker="lexical", hybrid_candidates=8)

    def test_bm25_ranks_relevant_passage_first(self):
        result = BM25Retriever(self.passages).retrieve("Where is the Eiffel Tower located?", k=2)
        self.assertEqual(result.passages[0].id, "d1")
        self.assertEqual(result.calls, 1)
        self.assertGreater(result.scores[0], 0)

    def test_dense_hashing_ranks_relevant_passage_first(self):
        retriever = DenseRetriever(self.passages, HashingEmbedder(128))
        result = retriever.retrieve("Where is the Eiffel Tower located?", k=2)
        self.assertEqual(result.passages[0].id, "d1")

    def test_hybrid_ranks_relevant_passage_first(self):
        bm25 = BM25Retriever(self.passages)
        dense = DenseRetriever(self.passages, HashingEmbedder(128))
        hybrid = HybridRetriever(self.passages, bm25, dense, LexicalReranker(), candidate_k=4)
        result = hybrid.retrieve("Where is the Eiffel Tower located?", k=2)
        self.assertEqual(result.passages[0].id, "d1")
        self.assertEqual(result.calls, 1)
        self.assertIn("bm25_hits", result.metadata)

    def test_extractive_generator_cites_and_decomposes(self):
        result = ExtractiveGenerator().answer("Where is the Eiffel Tower located?", [EIFFEL, PARIS])
        self.assertIn("Paris", result.text)
        self.assertIn("[d1]", result.text)
        decomposition = SentenceClaimDecomposer().decompose(result.text)
        self.assertEqual(len(decomposition.claims), 1)
        self.assertEqual(decomposition.claims[0].cited_ids, ["d1"])

    def test_llama_cpp_generator_maps_chat_response(self):
        generator = LlamaCppGenerator.__new__(LlamaCppGenerator)
        generator.model_id = "fake.gguf"
        generator.max_new_tokens = 64
        generator.temperature = 0.0

        class FakeLlama:
            def __init__(self):
                self.calls = []

            def create_chat_completion(self, **kwargs):
                self.calls.append(kwargs)
                return {
                    "choices": [{"message": {"content": " Answer [d1]. "}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                }

        fake = FakeLlama()
        generator._llm = fake
        result = generator.answer("Where?", [EIFFEL])
        self.assertEqual(result.text, "Answer [d1].")
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 4)
        self.assertEqual(fake.calls[0]["max_tokens"], 64)
        self.assertEqual(fake.calls[0]["messages"][0]["role"], "user")

    def test_llm_decomposer_normalizes_bracketed_citation_ids(self):
        class FakeGenerator:
            def describe(self):
                return "fake"

            def complete(self, prompt, max_new_tokens=None):
                return GenerationResult(
                    text='```json\n[{"text": "Claim one. [d1]", "cited_ids": ["[d1]"]}]\n```',
                    llm_calls=1,
                    prompt_tokens=10,
                    completion_tokens=5,
                    latency_ms=1.0,
                )

        decomposition = LLMClaimDecomposer(FakeGenerator()).decompose("Claim one [d1].")
        self.assertEqual(len(decomposition.claims), 1)
        self.assertEqual(decomposition.claims[0].text, "Claim one.")
        self.assertEqual(decomposition.claims[0].cited_ids, ["d1"])

    def test_llm_decomposer_recovers_citation_from_answer_sentence(self):
        class FakeGenerator:
            def describe(self):
                return "fake"

            def complete(self, prompt, max_new_tokens=None):
                return GenerationResult(
                    text='[{"text": "Claim one."}]',
                    llm_calls=1,
                    prompt_tokens=10,
                    completion_tokens=5,
                    latency_ms=1.0,
                )

        decomposition = LLMClaimDecomposer(FakeGenerator()).decompose("Claim one [d1].")
        self.assertEqual(len(decomposition.claims), 1)
        self.assertEqual(decomposition.claims[0].cited_ids, ["d1"])


class VerificationAndUncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.verifier = CachedVerifier(LexicalVerifier())
        self.settings = UncertaintySettings()
        self.assessor = ClaimAssessor(self.verifier, RiskModel(self.settings.weights), self.settings)

    def test_lexical_verifier_support_refute_neutral(self):
        support = self.verifier.score("The Eiffel Tower is located in Paris.", EIFFEL.text)
        self.assertGreaterEqual(support.support, 0.8)
        self.assertLessEqual(support.refute, 0.1)

        refute = self.verifier.score("The Eiffel Tower was completed in 1900.", EIFFEL.text)
        self.assertGreaterEqual(refute.refute, 0.7)
        self.assertLessEqual(refute.support, 0.1)

        negation = self.verifier.score("Water does not boil at 100 degrees Celsius.", WATER.text)
        self.assertGreaterEqual(negation.refute, 0.7)

        neutral = self.verifier.score("Bananas are yellow.", EIFFEL.text)
        self.assertGreaterEqual(neutral.neutral, 0.7)
        for score in (support, refute, negation, neutral):
            self.assertAlmostEqual(score.support + score.refute + score.neutral, 1.0)

    def test_assessor_risk_and_noisy_or(self):
        supported_claim = Claim("c1", "The Eiffel Tower is located in Paris.")
        unsupported_claim = Claim("c2", "The moon is made of cheese.")
        supported = self.assessor.assess(supported_claim, [EIFFEL, PARIS, WATER])
        unsupported = self.assessor.assess(unsupported_claim, [EIFFEL, PARIS, WATER])
        self.assertGreater(supported.support, 0.8)
        self.assertLess(supported.risk, unsupported.risk)
        self.assertGreater(unsupported.risk, self.settings.tau_U)
        self.assertFalse(supported.u_model_available)
        self.assertEqual(supported.u_evidence, 1.0 - supported.support)
        two_passages = self.assessor.assess(supported_claim, [EIFFEL, Passage("d1b", EIFFEL.text)])
        self.assertGreaterEqual(two_passages.support, supported.support)

    def test_controller_gate_and_priority(self):
        controller = ClaimController(self.settings, ControllerSettings(), CostSettings())
        unsupported = Claim("c1", "The moon is made of cheese.")
        state = self.assessor.assess(unsupported, [EIFFEL])
        state.risk = 0.8
        state.support = 0.1
        state.contradiction = 0.0
        p0 = controller.priority(state, 0, True)
        p1 = controller.priority(state, 1, True)
        self.assertGreater(p0, p1)
        self.assertTrue(controller.needs_correction(state, True))
        self.assertTrue(controller.needs_correction(state, False))  # support < tau_S
        self.assertTrue(controller.is_retrieval_candidate(state, p0, 0, True))
        query = controller.claim_to_query("The moon is made of cheese.", "What is the moon made of?")
        self.assertIn("cheese", query)

    def test_risk_model_fit_and_confidence_aggregation(self):
        rows = [[0.1, 0.1, 0.1, 0.0], [0.2, 0.1, 0.1, 0.0], [0.8, 0.9, 0.9, 0.8], [0.9, 1.0, 0.9, 0.8]]
        labels = [0, 0, 1, 1]
        model = RiskModel([-0.5, 0.0, 1.4, 0.4, 1.0]).fit(rows, labels, l2=0.001)
        self.assertEqual(len(model.weights), 5)
        self.assertLess(model.predict(rows[0]), 0.5)
        self.assertGreater(model.predict(rows[3]), 0.5)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in model.predict_batch(rows)))
        self.assertAlmostEqual(aggregate_confidence([0.8, 0.5], "min"), 0.5)
        self.assertAlmostEqual(aggregate_confidence([0.8, 0.5], "mean"), 0.65)


if __name__ == "__main__":
    unittest.main()
