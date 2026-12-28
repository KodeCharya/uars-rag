from __future__ import annotations

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is optional")
class NLIVerifierPairOrderTest(unittest.TestCase):
    def test_score_passes_premise_then_hypothesis_and_maps_labels(self):
        import torch

        from uars_rag.types import EvidenceScore
        from uars_rag.verification import NLIVerifier

        class FakeTokenizer:
            def __init__(self) -> None:
                self.calls: list[tuple[list[str], list[str]]] = []

            def __call__(self, first, second, **_kwargs):
                self.calls.append((list(first), list(second)))
                return {"input_ids": torch.ones((len(first), 2))}

        class FakeOutput:
            def __init__(self, logits):
                self.logits = logits

        class FakeModel:
            def __call__(self, **_inputs):
                # contradiction=0.7, entailment=0.2, neutral=0.1
                row = torch.log(torch.tensor([0.7, 0.2, 0.1]))
                return FakeOutput(row.unsqueeze(0))

        verifier = NLIVerifier.__new__(NLIVerifier)
        verifier._torch = torch
        verifier.tokenizer = FakeTokenizer()
        verifier.model = FakeModel()
        verifier._id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

        score = verifier.score("Claim text.", "Premise text.")
        self.assertEqual(verifier.tokenizer.calls, [(["Premise text."], ["Claim text."])])
        self.assertIsInstance(score, EvidenceScore)
        self.assertAlmostEqual(score.refute, 0.7, places=5)
        self.assertAlmostEqual(score.support, 0.2, places=5)
        self.assertAlmostEqual(score.neutral, 0.1, places=5)

    def test_score_picks_strongest_sentence_judgment(self):
        import torch

        from uars_rag.verification import NLIVerifier

        class FakeTokenizer:
            def __call__(self, first, second, **_kwargs):
                return {"input_ids": torch.ones((len(first), 2))}

        class FakeModel:
            def __call__(self, **inputs):
                n = int(inputs["input_ids"].shape[0])
                # First sentence is neutral, second strongly entails.
                rows = torch.log(
                    torch.tensor(
                        [
                            [0.05, 0.05, 0.9],
                            [0.05, 0.9, 0.05],
                        ]
                    )
                )
                assert n == 2
                return type("Out", (), {"logits": rows})()

        verifier = NLIVerifier.__new__(NLIVerifier)
        verifier._torch = torch
        verifier.tokenizer = FakeTokenizer()
        verifier.model = FakeModel()
        verifier._id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

        score = verifier.score("Claim.", "First sentence. Second sentence.")
        self.assertAlmostEqual(score.support, 0.9, places=5)
        self.assertAlmostEqual(score.refute, 0.05, places=5)

    def test_unrelated_contradicting_sentence_does_not_veto_support(self):
        import torch

        from uars_rag.verification import NLIVerifier

        class FakeTokenizer:
            def __call__(self, first, second, **_kwargs):
                return {"input_ids": torch.ones((len(first), 2))}

        class FakeModel:
            def __call__(self, **inputs):
                n = int(inputs["input_ids"].shape[0])
                rows = torch.log(
                    torch.tensor(
                        [
                            [0.01, 0.98, 0.01],
                            [0.01, 0.01, 0.98],
                        ]
                    )
                )
                assert n == 2
                return type("Out", (), {"logits": rows})()

        verifier = NLIVerifier.__new__(NLIVerifier)
        verifier._torch = torch
        verifier.tokenizer = FakeTokenizer()
        verifier.model = FakeModel()
        verifier._id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

        score = verifier.score("Claim.", "Refuting sentence. Supporting sentence.")
        self.assertAlmostEqual(score.support, 0.98, places=5)
        self.assertAlmostEqual(score.refute, 0.01, places=5)


class SupportRuleTest(unittest.TestCase):
    def test_one_unrelated_contradiction_does_not_veto_a_supporting_passage(self):
        from uars_rag.evaluate import _support_against
        from uars_rag.types import EvidenceScore, Passage

        class FakeVerifier:
            def score(self, claim, passage):
                if passage == "supports":
                    return EvidenceScore(0.9, 0.05, 0.05)
                return EvidenceScore(0.05, 0.9, 0.05)

        passages = [Passage("a", "supports", "A"), Passage("b", "contradicts", "B")]
        max_support, max_refute, supported = _support_against(
            "Claim.", passages, FakeVerifier(), 0.55, 0.5
        )
        self.assertAlmostEqual(max_support, 0.9)
        self.assertAlmostEqual(max_refute, 0.9)
        self.assertTrue(supported)

    def test_contradiction_without_support_is_not_supported(self):
        from uars_rag.evaluate import _support_against
        from uars_rag.types import EvidenceScore, Passage

        class FakeVerifier:
            def score(self, claim, passage):
                return EvidenceScore(0.1, 0.8, 0.1)

        _, _, supported = _support_against(
            "Claim.", [Passage("a", "refutes", "A")], FakeVerifier(), 0.55, 0.5
        )
        self.assertFalse(supported)


if __name__ == "__main__":
    unittest.main()
