import json
import tempfile
import unittest
from pathlib import Path

from uars_rag.calibration import (
    cross_fitted_predictions,
    extract_claim_rows,
    fit_and_evaluate,
    fit_from_evaluation_files,
    save_risk_model,
)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        # Clearly separable synthetic signal rows.
        self.rows = [
            [0.1, 0.1, 0.1, 0.0],
            [0.2, 0.1, 0.2, 0.0],
            [0.1, 0.2, 0.1, 0.0],
            [0.2, 0.2, 0.2, 0.1],
            [0.8, 0.9, 0.8, 0.8],
            [0.9, 0.8, 0.9, 0.7],
            [0.8, 0.8, 0.8, 0.8],
            [0.9, 0.9, 0.9, 0.9],
        ]
        self.labels = [0, 0, 0, 0, 1, 1, 1, 1]

    def test_cross_fitted_predictions(self):
        predictions, fold_weights, folds = cross_fitted_predictions(
            self.rows, self.labels, folds=4, l2=0.01, seed=3
        )
        self.assertEqual(len(predictions), 8)
        self.assertEqual(folds, 4)
        self.assertEqual(len(fold_weights), 4)
        self.assertLess(max(predictions[:4]), min(predictions[4:]))

    def test_fit_and_evaluate_reports_calibration(self):
        result = fit_and_evaluate(self.rows, self.labels, folds=4, l2=0.01, seed=3)
        self.assertEqual(len(result["weights"]), 5)
        self.assertEqual(result["n"], 8)
        self.assertEqual(result["folds"], 4)
        self.assertEqual(result["cross_fitted"]["n"], 8)
        self.assertIn("ece", result["cross_fitted"])
        self.assertIn("auroc", result["cross_fitted"])
        self.assertGreater(result["cross_fitted"]["auroc"], 0.9)

    def test_extract_and_save_from_evaluations(self):
        payload = [
            {
                "system": "uars_rag",
                "example_id": "q1",
                "claims": [
                    {
                        "claim_id": "c1",
                        "signals": [0.1, 0.1, 0.1, 0.0],
                        "supported_gold": True,
                        "supported_retrieved": True,
                    },
                    {
                        "claim_id": "c2",
                        "signals": None,
                        "supported_gold": False,
                        "supported_retrieved": False,
                    },
                ],
            },
            {
                "system": "uars_rag",
                "example_id": "q2",
                "claims": [
                    {
                        "claim_id": "c1",
                        "signals": [0.9, 0.9, 0.9, 0.8],
                        "supported_gold": False,
                        "supported_retrieved": False,
                    }
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / "evaluations.jsonl"
            path.write_text("\n".join(json.dumps(p) for p in payload) + "\n", encoding="utf-8")
            rows = extract_claim_rows([path])
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["label"] for r in rows], [1, 0])
            # Two rows are enough for fitting, but cross-fitting with folds=4 uses 2.
            result = fit_from_evaluation_files([path], folds=4, l2=0.01, seed=1)
            self.assertEqual(result["n_claims"], 2)
            self.assertEqual(result["folds"], 2)
            out = tmp / "risk_model.json"
            save_risk_model(result, out)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["weights"]), 5)
            self.assertEqual(saved["features"][0], "U_model")


if __name__ == "__main__":
    unittest.main()
