"""Command-line interface for data preparation, runs, summaries, and comparisons."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .calibration import fit_from_evaluation_files, save_risk_model
from .config import load_config, validate_config
from .data import (
    load_examples,
    read_jsonl,
    sha256_file,
    split_examples,
    write_jsonl_atomic,
)
from .datasets import (
    convert_asqa,
    convert_fever,
    convert_hotpotqa,
    convert_ragtruth,
    convert_truthfulqa,
)
from .experiment import ExperimentRunner, format_summary_table
from .stats import compare_record_maps
from .tracking import atomic_write_json

DEFAULT_COMPARE_METRICS = [
    "correct",
    "answer_f1",
    "answer_group_recall",
    "claim_support_gold",
    "claim_support_retrieved",
    "faithful_retrieved",
    "citation_precision",
    "citation_recall",
    "cost",
    "retrieval_calls",
    "edit_calls",
    "llm_calls",
]


def _cmd_prepare(args: argparse.Namespace) -> int:
    if args.dataset == "hotpotqa":
        result = convert_hotpotqa(
            args.input, args.out, limit=args.limit, seed=args.seed,
            split=args.split or "dev",
        )
    elif args.dataset == "fever":
        if not args.wiki_pages:
            raise SystemExit("--wiki-pages is required for FEVER.")
        result = convert_fever(
            args.input, args.wiki_pages, args.out, limit=args.limit, seed=args.seed
        )
    elif args.dataset == "truthfulqa":
        if not args.corpus:
            raise SystemExit("--corpus is required for TruthfulQA (it ships no retrieval corpus).")
        result = convert_truthfulqa(
            args.input, args.corpus, args.out, limit=args.limit, seed=args.seed
        )
    elif args.dataset in {"asqa", "alce-asqa"}:
        result = convert_asqa(args.input, args.out, limit=args.limit, seed=args.seed)
    elif args.dataset == "ragtruth":
        if not args.source_info:
            raise SystemExit("--source-info is required for RAGTruth.")
        result = convert_ragtruth(
            args.input,
            args.source_info,
            args.out,
            limit=args.limit,
            seed=args.seed,
            split=args.split or "test",
            quality=args.quality,
            exclude_implicit_true=args.exclude_implicit_true,
        )
    else:
        raise SystemExit(f"Unknown dataset: {args.dataset}")
    print(json.dumps({"dataset": args.dataset, "out": str(args.out), **result}, indent=2))
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    examples = load_examples(args.examples)
    calibration, test = split_examples(examples, args.calibration_fraction, args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = out_dir / "calibration.jsonl"
    test_path = out_dir / "test.jsonl"
    write_jsonl_atomic(calibration_path, [e.to_dict() for e in calibration])
    write_jsonl_atomic(test_path, [e.to_dict() for e in test])
    manifest = {
        "source": str(args.examples),
        "source_sha256": sha256_file(args.examples),
        "seed": args.seed,
        "calibration_fraction": args.calibration_fraction,
        "n_source": len(examples),
        "n_calibration": len(calibration),
        "n_test": len(test),
        "calibration_examples_sha256": sha256_file(calibration_path),
        "test_examples_sha256": sha256_file(test_path),
        "calibration_ids": [e.id for e in calibration],
        "test_ids": [e.id for e in test],
    }
    atomic_write_json(out_dir / "split_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.max_examples is not None:
        config.data.max_examples = args.max_examples
    if args.seed is not None:
        config.run.seed = args.seed
    if args.no_cache:
        config.run.cache_enabled = False
    if args.systems:
        config.systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    if args.run_name:
        config.run.run_name = args.run_name
    validate_config(config)
    runner = ExperimentRunner(config, command=" ".join(sys.argv))
    runner.run(run_id=args.run_id)
    return 0


def _load_map(path: str | Path) -> dict[str, dict[str, Any]]:
    records = read_jsonl(path)
    return {str(r["example_id"]): r for r in records}


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = _load_map(Path(args.baseline) / "per_example.jsonl")
    proposed = _load_map(Path(args.proposed) / "per_example.jsonl")
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()] if args.metrics else DEFAULT_COMPARE_METRICS
    result = compare_record_maps(
        baseline,
        proposed,
        metrics,
        n_boot=args.n_boot,
        confidence=args.confidence,
        seed=args.seed,
        binary_metrics=("correct", "faithful_retrieved", "faithful_gold"),
    )
    result = {
        "baseline": args.baseline,
        "proposed": args.proposed,
        **result,
    }
    if args.out:
        atomic_write_json(args.out, result)
    print(
        f"Compared {result['n_common_examples']} paired examples; "
        f"Holm family size = {result['holm_family_size']}."
    )
    for metric, entry in result["comparison"].items():
        diff = entry.get("diff")
        lo, hi = entry.get("ci_low"), entry.get("ci_high")
        p = entry.get("p_value")
        adj = entry.get("p_value_holm")
        diff_s = "n/a" if diff is None else f"{diff:+.4f}"
        ci_s = "n/a" if lo is None or hi is None else f"[{lo:+.4f}, {hi:+.4f}]"
        p_s = "n/a" if p is None else f"{p:.4f}"
        adj_s = "n/a" if adj is None else f"{adj:.4f}"
        print(f"{metric:28s} diff={diff_s:>9s} CI={ci_s:>22s} p={p_s:>8s} p_holm={adj_s:>8s} ({entry.get('test')})")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    result = fit_from_evaluation_files(
        args.evaluations, folds=args.folds, l2=args.l2, seed=args.seed
    )
    if args.out:
        save_risk_model(result, args.out)
    summary = {
        "n_claims": result["n_claims"],
        "folds": result["folds"],
        "weights": result["weights"],
        "features": result["features"],
        "cross_fitted": result["cross_fitted"],
        "in_sample": result["in_sample"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.out:
        print(f"Wrote fitted risk model to {args.out}")
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    summary_path = Path(args.run) / "summary.json"
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    print(format_summary_table(summary))
    comparisons_path = Path(args.run) / "comparisons.json"
    if args.comparisons and comparisons_path.exists():
        with comparisons_path.open("r", encoding="utf-8") as handle:
            comparisons = json.load(handle)
        for name, entry in comparisons.items():
            print(f"\n{name}: n={entry.get('n_common_examples')}")
            for metric, value in entry.get("comparison", {}).items():
                diff = value.get("diff")
                print(
                    f"  {metric:28s} diff={'n/a' if diff is None else f'{diff:+.4f}'} "
                    f"p={value.get('p_value')} p_holm={value.get('p_value_holm')}"
                )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uars-rag",
        description="UARS-RAG experimental harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Convert a local public dataset to canonical JSONL.")
    prepare.add_argument(
        "--dataset",
        required=True,
        choices=["hotpotqa", "fever", "truthfulqa", "asqa", "alce-asqa", "ragtruth"],
    )
    prepare.add_argument("--input", required=True, help="Raw claims/QA/responses JSON, JSONL, or Parquet file.")
    prepare.add_argument("--out", required=True, help="Output directory.")
    prepare.add_argument("--limit", type=int, default=0, help="Max examples (0 = all).")
    prepare.add_argument("--seed", type=int, default=13)
    prepare.add_argument("--wiki-pages", help="FEVER wiki pages JSONL file or directory.")
    prepare.add_argument("--corpus", help="External corpus JSONL for TruthfulQA.")
    prepare.add_argument("--source-info", help="RAGTruth source_info.jsonl file.")
    prepare.add_argument("--split", default=None, help="Split filter: HotpotQA label (default dev) or RAGTruth split (default test; 'all' allowed).")
    prepare.add_argument("--quality", default="good", help="RAGTruth quality filter (default good; 'all' allowed).")
    prepare.add_argument("--exclude-implicit-true", action="store_true", help="RAGTruth: do not treat implicit_true spans as hallucinations.")
    prepare.set_defaults(func=_cmd_prepare)

    split = sub.add_parser("split", help="Create stratified calibration and test example files.")
    split.add_argument("--examples", required=True, help="Canonical examples.jsonl.")
    split.add_argument("--out-dir", required=True)
    split.add_argument("--calibration-fraction", type=float, default=0.5)
    split.add_argument("--seed", type=int, default=13)
    split.set_defaults(func=_cmd_split)

    run = sub.add_parser("run", help="Run the configured system comparison.")
    run.add_argument("--config", required=True)
    run.add_argument("--run-id", default=None)
    run.add_argument("--run-name", default=None)
    run.add_argument("--max-examples", type=int, default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--systems", default=None, help="Comma-separated subset of system names.")
    run.add_argument("--no-cache", action="store_true")
    run.set_defaults(func=_cmd_run)

    compare = sub.add_parser("compare", help="Paired comparison of two system result directories.")
    compare.add_argument("--baseline", required=True, help="Directory containing per_example.jsonl.")
    compare.add_argument("--proposed", required=True, help="Directory containing per_example.jsonl.")
    compare.add_argument("--out", default=None, help="Optional comparison JSON output path.")
    compare.add_argument("--metrics", default=None)
    compare.add_argument("--n-boot", type=int, default=10000)
    compare.add_argument("--confidence", type=float, default=0.95)
    compare.add_argument("--seed", type=int, default=13)
    compare.set_defaults(func=_cmd_compare)

    calibrate = sub.add_parser(
        "calibrate",
        help="Fit and cross-validate risk weights from claim evaluations.",
    )
    calibrate.add_argument(
        "--evaluations",
        nargs="+",
        required=True,
        help="One or more evaluations.jsonl files from uncertainty-enabled systems.",
    )
    calibrate.add_argument("--out", default=None, help="Output risk_model.json path.")
    calibrate.add_argument("--folds", type=int, default=5)
    calibrate.add_argument("--l2", type=float, default=0.01)
    calibrate.add_argument("--seed", type=int, default=13)
    calibrate.set_defaults(func=_cmd_calibrate)

    summarize = sub.add_parser("summarize", help="Print a saved run summary.")
    summarize.add_argument("--run", required=True, help="Run result directory.")
    summarize.add_argument("--comparisons", action="store_true")
    summarize.set_defaults(func=_cmd_summarize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
