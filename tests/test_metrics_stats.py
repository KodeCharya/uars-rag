import math
import unittest

from uars_rag.metrics import (
    answer_group_recall,
    best_token_f1,
    calibration_metrics,
    is_correct_answer,
    token_f1,
)
from uars_rag.stats import (
    compare_record_maps,
    holm_bonferroni,
    mcnemar_test,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)
from uars_rag.text import (
    extract_citations,
    normalize_answer,
    split_sentences,
    strip_citations,
)


class TextTests(unittest.TestCase):
    def test_split_keeps_trailing_citation_with_sentence(self):
        text = "The Eiffel Tower is in Paris [d1]. It was completed in 1889."
        spans = split_sentences(text)
        self.assertEqual(len(spans), 2)
        self.assertEqual(extract_citations(spans[0][0]), ["d1"])
        self.assertIn("Paris", spans[0][0])
        self.assertIn("1889", spans[1][0])

    def test_split_attaches_separate_citation_fragment(self):
        text = "Paris is the capital of France. [d2]. The Seine flows through Paris."
        spans = split_sentences(text)
        self.assertEqual(len(spans), 2)
        self.assertEqual(extract_citations(spans[0][0]), ["d2"])
        self.assertIn("Seine", spans[1][0])

    def test_split_keeps_initials_and_common_abbreviations(self):
        text = "The Casual Vacancy is a novel by J. K. Rowling. Dr. Smith visited the U.S. Army base."
        spans = split_sentences(text)
        self.assertEqual(len(spans), 2)
        self.assertIn("J. K. Rowling.", spans[0][0])
        self.assertIn("Dr. Smith", spans[1][0])
        self.assertIn("U.S. Army", spans[1][0])

    def test_citation_helpers(self):
        text = "Claim one [a] and claim two [b] and again [a]."
        self.assertEqual(extract_citations(text), ["a", "b"])
        self.assertEqual(strip_citations(text), "Claim one and claim two and again.")

    def test_normalize_answer(self):
        self.assertEqual(normalize_answer(" The Eiffel Tower! "), "eiffel tower")


class MetricTests(unittest.TestCase):
    def test_answer_scoring(self):
        self.assertTrue(is_correct_answer("Paris is the capital of France [d2].", ["Paris"]))
        self.assertFalse(is_correct_answer("Lyon is a city.", ["Paris"]))
        self.assertFalse(is_correct_answer("", ["Paris"]))
        self.assertAlmostEqual(token_f1("the eiffel tower", "eiffel tower"), 0.8)
        self.assertEqual(token_f1("paris", "paris france"), 2 * 1.0 * 0.5 / 1.5)
        self.assertEqual(best_token_f1("paris", ["lyon", "paris"]), 1.0)
        self.assertAlmostEqual(answer_group_recall("Alice and Bob won.", [["Alice"], ["Bob"], ["Carol"]]), 2 / 3)
        self.assertEqual(answer_group_recall("Alice won.", [["Alice"]]), 1.0)
        self.assertIsNone(answer_group_recall("Alice won.", []))

    def test_calibration_metrics(self):
        result = calibration_metrics([0.9, 0.1], [1, 0])
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["auroc"], 1.0)
        self.assertAlmostEqual(result["auprc"], 1.0)
        self.assertAlmostEqual(result["brier"], 0.01)
        self.assertAlmostEqual(result["ece"], 0.1)
        self.assertAlmostEqual(result["risk_coverage"]["0.5"], 0.0)
        self.assertAlmostEqual(result["risk_coverage"]["1.0"], 0.5)
        self.assertAlmostEqual(result["aurc"], 0.25)

    def test_calibration_single_class_has_no_auroc(self):
        result = calibration_metrics([0.8, 0.7], [1, 1])
        self.assertIsNone(result["auroc"])
        self.assertAlmostEqual(result["auprc"], 1.0)
        self.assertEqual(calibration_metrics([], [])["n"], 0)

    def test_calibration_rejects_non_binary(self):
        with self.assertRaises(ValueError):
            calibration_metrics([0.5], [2])


class StatisticsTests(unittest.TestCase):
    def test_paired_bootstrap_constant_gain(self):
        baseline = [0.0] * 20
        proposed = [1.0] * 20
        result = paired_bootstrap_ci(baseline, proposed, n_boot=200, seed=7)
        self.assertEqual(result["n"], 20)
        self.assertAlmostEqual(result["diff"], 1.0)
        self.assertAlmostEqual(result["ci_low"], 1.0)
        self.assertAlmostEqual(result["ci_high"], 1.0)
        self.assertEqual(result["p_value"], 0.0)

    def test_paired_bootstrap_skips_nulls(self):
        result = paired_bootstrap_ci([1.0, None, 2.0], [2.0, 3.0, 4.0], n_boot=50, seed=1)
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["diff"], 1.5)

    def test_mcnemar(self):
        baseline = [1] * 10 + [0] * 10
        proposed = [1] * 10 + [1] * 10
        result = mcnemar_test(baseline, proposed)
        self.assertEqual(result["proposed_only_correct"], 10)
        self.assertEqual(result["baseline_only_correct"], 0)
        self.assertAlmostEqual(result["p_value"], 2 / 1024, places=6)

    def test_holm_and_wilcoxon(self):
        adjusted = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)
        self.assertEqual(set(adjusted), {"a", "b", "c"})
        result = wilcoxon_signed_rank([1, 2, 3, 4, 5], [2, 2, 4, 4, 6])
        self.assertEqual(result["n"], 3)

    def test_compare_record_maps(self):
        baseline = {f"q{i}": {"correct": i < 5, "cost": 1.0} for i in range(10)}
        proposed = {f"q{i}": {"correct": True, "cost": 2.0} for i in range(10)}
        result = compare_record_maps(
            baseline,
            proposed,
            ["correct", "cost"],
            n_boot=100,
            seed=3,
        )
        self.assertEqual(result["n_common_examples"], 10)
        self.assertEqual(result["comparison"]["correct"]["test"], "mcnemar_exact")
        self.assertEqual(result["comparison"]["cost"]["test"], "paired_bootstrap")
        self.assertAlmostEqual(result["comparison"]["cost"]["diff"], 1.0)
        self.assertEqual(result["holm_family_size"], 2)
        self.assertIsNotNone(result["comparison"]["cost"]["p_value_holm"])


if __name__ == "__main__":
    unittest.main()
