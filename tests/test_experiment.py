import json
import tempfile
import unittest
from pathlib import Path

from uars_rag.cli import main as cli_main
from uars_rag.config import load_config
from uars_rag.experiment import ExperimentRunner
from uars_rag.tracking import JsonCache


class ExperimentTests(unittest.TestCase):
    def test_smoke_experiment_end_to_end(self):
        cfg = load_config("configs/smoke.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg.run.output_dir = str(tmp / "results")
            cfg.run.log_dir = str(tmp / "logs")
            cfg.run.cache_dir = str(tmp / "cache")
            cfg.run.cache_enabled = False
            cfg.data.max_examples = 3
            cfg.evaluation.n_bootstrap = 30
            cfg.evaluation.comparison_metrics = ["correct", "cost", "claim_support_retrieved"]
            runner = ExperimentRunner(cfg, command="unit-test")
            summary = runner.run(run_id="test_run")
            self.assertEqual(set(summary), set(cfg.systems))
            run_dir = tmp / "results" / "test_run"
            self.assertTrue((run_dir / "manifest.json").exists())
            self.assertTrue((run_dir / "summary.json").exists())
            self.assertTrue((run_dir / "comparisons.json").exists())
            self.assertTrue((run_dir / "config.resolved.json").exists())
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["run_id"], "test_run")
            self.assertEqual(manifest["data"]["n_examples"], 3)
            self.assertEqual(manifest["command"], "unit-test")
            self.assertIn("python", manifest["environment"])
            for name in cfg.systems:
                metrics = json.loads((run_dir / name / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["n_examples"], 3)
                self.assertEqual(metrics["n_errors"], 0)
                self.assertIn("unfaithful_claim_rate_gold", metrics)
                self.assertIn("calibration", metrics)
                self.assertTrue((run_dir / name / "predictions.jsonl").exists())
                self.assertTrue((run_dir / name / "per_example.jsonl").exists())
                self.assertTrue((run_dir / name / "evaluations.jsonl").exists())
            comparisons = json.loads((run_dir / "comparisons.json").read_text(encoding="utf-8"))
            self.assertIn("naive_rag__vs__uars_rag", comparisons)
            self.assertIn("adaptive_rag__vs__uars_rag", comparisons)
            self.assertTrue((tmp / "logs" / "test_run" / "events.jsonl").exists())

            # CLI compare works on the saved per-example records.
            out_path = tmp / "manual_comparison.json"
            rc = cli_main(
                [
                    "compare",
                    "--baseline", str(run_dir / "hybrid_rag"),
                    "--proposed", str(run_dir / "uars_rag"),
                    "--metrics", "correct,cost,claim_support_retrieved",
                    "--n-boot", "30",
                    "--out", str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())

    def test_cache_roundtrip_and_disabled_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = JsonCache(tmp, enabled=True)
            key = {"question": "q", "passages": [["d1", "text"]]}
            self.assertIsNone(cache.get("generation", key))
            cache.set("generation", key, {"text": "answer", "llm_calls": 1})
            self.assertEqual(cache.get("generation", key)["text"], "answer")
            self.assertEqual(cache.count("generation"), 1)
            disabled = JsonCache(tmp, enabled=False)
            self.assertIsNone(disabled.get("generation", key))
            disabled.set("generation", key, {"text": "other"})
            self.assertEqual(cache.get("generation", key)["text"], "answer")


if __name__ == "__main__":
    unittest.main()
