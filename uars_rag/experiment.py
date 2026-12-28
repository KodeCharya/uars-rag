"""End-to-end experiment orchestration."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .claims import ClaimDecomposer, make_decomposer
from .config import ExperimentConfig, validate_config
from .controller import ClaimController
from .data import load_corpus, load_examples, sample_examples, sha256_file, sha256_json
from .evaluate import aggregate_evaluations, evaluate_output
from .generation import CachingGenerator, Generator, make_generator
from .retrieval import build_retrievers
from .stats import compare_record_maps, random_seed
from .systems import ConfigurableRAG, Retriever, SinglePassRAG
from .tracking import JsonCache, RunTracker, create_run_id
from .types import Passage, SystemOutput
from .uncertainty import ClaimAssessor, RiskModel
from .verification import Verifier, make_verifier


def format_summary_table(summary: dict[str, Any]) -> str:
    headers = [
        "system", "acc", "unf_gold", "unf_ret", "citP", "citR", "retr", "edit",
        "cost", "cost/cor", "ECE", "AUROC",
    ]
    rows: list[list[str]] = []
    for name, m in summary.items():
        cal = m.get("calibration") or {}
        rows.append(
            [
                name,
                _fmt(m.get("correctness")),
                _fmt(m.get("unfaithful_claim_rate_gold")),
                _fmt(m.get("unfaithful_claim_rate_retrieved")),
                _fmt(m.get("citation_precision")),
                _fmt(m.get("citation_recall")),
                _fmt(m.get("retrieval_calls_mean")),
                _fmt(m.get("edit_calls_mean")),
                _fmt(m.get("cost_mean")),
                _fmt(m.get("cost_per_correct_answer")),
                _fmt(cal.get("ece")),
                _fmt(cal.get("auroc")),
            ]
        )
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i]) for i in range(len(headers))]
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, command: str | None = None) -> None:
        validate_config(config)
        self.config = config
        self.command = command

    def _load_data(self) -> tuple[list[Passage], list[Any], dict[str, Any]]:
        cfg = self.config
        passages = load_corpus(cfg.data.corpus_path)
        all_examples = load_examples(cfg.data.examples_path)
        seed = cfg.data.sample_seed if cfg.data.sample_seed is not None else cfg.run.seed
        examples = sample_examples(all_examples, cfg.data.max_examples, seed)
        corpus_ids = {p.id for p in passages}
        missing_gold = sum(1 for e in examples for g in e.gold_passages if g not in corpus_ids)
        datasets = Counter(e.dataset for e in examples)
        meta = {
            "corpus_path": str(cfg.data.corpus_path),
            "examples_path": str(cfg.data.examples_path),
            "corpus_sha256": sha256_file(cfg.data.corpus_path),
            "examples_sha256": sha256_file(cfg.data.examples_path),
            "n_corpus": len(passages),
            "n_examples": len(examples),
            "n_examples_available": len(all_examples),
            "max_examples": cfg.data.max_examples,
            "sample_seed": seed,
            "datasets": dict(sorted(datasets.items())),
            "example_ids_sha256": sha256_json([e.id for e in examples]),
            "missing_gold_passage_links": missing_gold,
        }
        return passages, examples, meta

    def _build_generator(self, cache: JsonCache) -> Generator:
        generator = make_generator(self.config.generation)
        if cache.enabled:
            generator = CachingGenerator(generator, cache)
        return generator

    def _build_decomposers(self, generator: Generator) -> tuple[ClaimDecomposer, ClaimDecomposer]:
        cfg = self.config
        internal = make_decomposer(cfg.claims.backend, generator, cfg.claims.max_new_tokens)
        eval_decomposer = make_decomposer(
            cfg.evaluation.decomposer, generator, cfg.claims.max_new_tokens
        )
        return internal, eval_decomposer

    def _build_systems(
        self,
        retrievers: dict[str, Retriever],
        generator: Generator,
        internal_decomposer: ClaimDecomposer,
        eval_decomposer: ClaimDecomposer,
        internal_verifier: Verifier,
    ) -> dict[str, Any]:
        cfg = self.config
        risk_model = RiskModel(cfg.uncertainty.weights)
        assessor = ClaimAssessor(internal_verifier, risk_model, cfg.uncertainty)
        controller = ClaimController(cfg.uncertainty, cfg.controller, cfg.cost)
        hybrid = retrievers["hybrid"]
        naive = retrievers[cfg.retrieval.naive_backend]

        def configurable(**flags: Any) -> ConfigurableRAG:
            return ConfigurableRAG(
                retriever=hybrid,
                generator=generator,
                decomposer=internal_decomposer,
                assessor=assessor,
                controller=controller,
                uncertainty=cfg.uncertainty,
                cost_weights=cfg.cost,
                initial_k=cfg.retrieval.initial_k,
                claim_k=cfg.retrieval.claim_k,
                monotone_acceptance=cfg.controller.monotone_acceptance,
                **flags,
            )

        registry = {
            "naive_rag": lambda: SinglePassRAG(
                "naive_rag", naive, generator, cfg.retrieval.initial_k, eval_decomposer
            ),
            "hybrid_rag": lambda: SinglePassRAG(
                "hybrid_rag", hybrid, generator, cfg.retrieval.initial_k, eval_decomposer
            ),
            "verification_rag": lambda: configurable(
                name="verification_rag",
                use_uncertainty=False,
                adaptive=False,
                cost_aware_stopping=False,
                enable_abstention=False,
            ),
            "uncertainty_rag": lambda: configurable(
                name="uncertainty_rag",
                use_uncertainty=True,
                adaptive=False,
                cost_aware_stopping=False,
                enable_abstention=False,
            ),
            "adaptive_rag": lambda: configurable(
                name="adaptive_rag",
                use_uncertainty=False,
                adaptive=True,
                cost_aware_stopping=False,
                enable_abstention=False,
            ),
            "uars_rag": lambda: configurable(
                name="uars_rag",
                use_uncertainty=True,
                adaptive=True,
                cost_aware_stopping=True,
                enable_abstention=cfg.controller.enable_abstention,
            ),
        }
        return {name: registry[name]() for name in cfg.systems}

    def run(self, run_id: str | None = None) -> dict[str, Any]:
        cfg = self.config
        random_seed(cfg.run.seed)
        run_id = run_id or create_run_id(cfg.run.run_name)
        passages, examples, data_meta = self._load_data()
        corpus_by_id = {p.id: p for p in passages}
        cache = JsonCache(cfg.run.cache_dir, enabled=cfg.run.cache_enabled)
        tracker = RunTracker(
            cfg.run.output_dir,
            cfg.run.log_dir,
            run_id,
            cfg,
            data_meta,
            command=self.command,
        )
        tracker.record_event(
            "data_loaded",
            n_corpus=len(passages),
            n_examples=len(examples),
            datasets=data_meta["datasets"],
        )

        retrievers = build_retrievers(cfg.retrieval, passages)
        generator = self._build_generator(cache)
        internal_decomposer, eval_decomposer = self._build_decomposers(generator)
        eval_verifier = make_verifier(cfg.evaluation.verifier, cfg.evaluation.nli_model)
        internal_config = (cfg.verification.backend, cfg.verification.nli_model)
        eval_config = (cfg.evaluation.verifier, cfg.evaluation.nli_model)
        # Share one verifier (and its score cache) when both use the same model.
        # This avoids loading a second NLI model on memory-limited machines.
        internal_verifier = (
            eval_verifier
            if internal_config == eval_config
            else make_verifier(cfg.verification.backend, cfg.verification.nli_model)
        )
        systems = self._build_systems(
            retrievers, generator, internal_decomposer, eval_decomposer, internal_verifier
        )
        tracker.record_event(
            "components_ready",
            systems=list(systems.keys()),
            generator=generator.describe(),
            embedder=cfg.retrieval.embedder,
            reranker=cfg.retrieval.reranker,
            verifier=cfg.verification.backend,
            cache_enabled=cfg.run.cache_enabled,
        )

        summary: dict[str, Any] = {}
        record_maps: dict[str, dict[str, dict[str, Any]]] = {}
        for system_name, system in systems.items():
            tracker.record_event("system_started", system=system_name)
            outputs: list[dict[str, Any]] = []
            per_records: list[dict[str, Any]] = []
            evaluations = []
            for example in examples:
                try:
                    output = system.run(example)
                except Exception as exc:  # keep the grid running; record the failure
                    output = SystemOutput(
                        system=system_name,
                        example_id=example.id,
                        answer="",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                evaluation = evaluate_output(
                    output,
                    example,
                    corpus_by_id,
                    eval_verifier,
                    eval_decomposer,
                    cfg.evaluation,
                    cfg.cost,
                )
                outputs.append(output.to_dict())
                per_records.append(evaluation.to_record())
                evaluations.append(evaluation)
            metrics = aggregate_evaluations(evaluations)
            metrics["system"] = system_name
            tracker.system_dir(system_name)
            tracker.write_jsonl(f"{system_name}/predictions.jsonl", outputs)
            tracker.write_jsonl(f"{system_name}/per_example.jsonl", per_records)
            tracker.write_jsonl(
                f"{system_name}/evaluations.jsonl", [e.to_dict() for e in evaluations]
            )
            tracker.write_json(f"{system_name}/metrics.json", metrics)
            summary[system_name] = metrics
            record_maps[system_name] = {r["example_id"]: r for r in per_records}
            tracker.record_event(
                "system_finished",
                system=system_name,
                correctness=metrics.get("correctness"),
                n_errors=metrics.get("n_errors"),
                cache_hits=getattr(generator, "hits", 0) if isinstance(generator, CachingGenerator) else 0,
            )

        tracker.write_json("summary.json", summary)
        if cfg.evaluation.run_comparisons:
            comparisons = self._run_comparisons(record_maps)
            tracker.write_json("comparisons.json", comparisons)
            tracker.record_event("comparisons_finished", n=len(comparisons))

        tracker.finish(summary)
        print(format_summary_table(summary))
        print(f"\nResults: {tracker.result_dir}")
        print(f"Logs:    {tracker.log_dir}")
        return summary

    def _run_comparisons(
        self, record_maps: dict[str, dict[str, dict[str, Any]]]
    ) -> dict[str, Any]:
        cfg = self.config
        names = list(record_maps.keys())
        pairs: list[tuple[str, str]] = []
        if "naive_rag" in names:
            for name in names:
                if name != "naive_rag":
                    pairs.append(("naive_rag", name))
        if "uars_rag" in names:
            for baseline in ("hybrid_rag", "verification_rag", "uncertainty_rag", "adaptive_rag"):
                if baseline in names and baseline != "naive_rag":
                    pairs.append((baseline, "uars_rag"))
        seen_pairs: set[tuple[str, str]] = set()
        results: dict[str, Any] = {}
        for baseline, proposed in pairs:
            if (baseline, proposed) in seen_pairs:
                continue
            seen_pairs.add((baseline, proposed))
            result = compare_record_maps(
                record_maps[baseline],
                record_maps[proposed],
                cfg.evaluation.comparison_metrics,
                n_boot=cfg.evaluation.n_bootstrap,
                confidence=cfg.evaluation.bootstrap_confidence,
                seed=cfg.evaluation.bootstrap_seed,
                binary_metrics=("correct", "faithful_retrieved", "faithful_gold"),
            )
            results[f"{baseline}__vs__{proposed}"] = {
                "baseline": baseline,
                "proposed": proposed,
                **result,
            }
        return results
