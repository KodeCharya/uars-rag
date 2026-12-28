# UARS-RAG experiment harness

This repository contains the experimental framework for the research proposal in
[`research/UARS-RAG_research_proposal.md`](research/UARS-RAG_research_proposal.md).
The framework compares a cumulative ladder of RAG systems:

| System | Retrieval | Claim verification | Uncertainty gate | Extra claim-targeted retrieval | Cost-aware stop | Monotone edit | Abstention |
|---|---|---|---|---|---|---|---|
| `naive_rag` | dense top-k | no | no | no | no | n/a | no |
| `hybrid_rag` | BM25 + dense + rerank | no | no | no | no | n/a | no |
| `verification_rag` | hybrid | yes | no (`S`/`K` gate) | no | no | yes | no |
| `uncertainty_rag` | hybrid | yes | yes (calibrated risk) | no | no | yes | no |
| `adaptive_rag` | hybrid | yes | no (`S`/`K` gate) | yes, fixed limits | no | yes | no |
| `uars_rag` | hybrid | yes | yes (calibrated risk) | yes | yes | yes | budget-exhausted only |

All systems share the same retriever, generator, corpus, and prompts. The
evaluator runs after the system finishes and does not use the system's own
verification decisions. A system's stated claim confidences are used only for the
calibration metrics. When an LLM claim decomposer is configured, its calls are
charged to every system so that all systems pay for the same reporting
decomposition; verifier calls made by the evaluator are measurement cost and
are not charged to any system.

**Status: engineering scaffold, not a result.** The smoke configuration uses
deterministic stand-ins (hashing embedder, lexical verifier, extractive
generator). Its six systems tie because the extractive generator mostly copies a
retrieved sentence and therefore rarely creates an unsupported claim. Smoke
results check plumbing only. A real-stack CPU validation on 4 HotpotQA questions
also completed with no runtime errors (see Real backends), but 4 examples cannot
support any comparative claim. Do not cite smoke or validation runs as evidence;
do not claim UARS-RAG is better until the real stack is run on a test split with
paired confidence intervals.

## Quick start

Requires Python 3.10+ with `numpy`, `scipy`, and `PyYAML` (see `pyproject.toml`).

```bash
# Optional editable install
pip install -e .

# Run the offline smoke comparison (8 synthetic questions)
python3 -m uars_rag.cli run --config configs/smoke.yaml

# Print a saved summary (and paired comparisons)
python3 -m uars_rag.cli summarize --run results/<run_id> --comparisons

# Compare two saved system directories with a 10,000-resample paired bootstrap
python3 -m uars_rag.cli compare \
  --baseline results/<run_id>/adaptive_rag \
  --proposed results/<run_id>/uars_rag \
  --out results/<run_id>/adaptive_vs_uars.json

# Unit tests (offline, standard library unittest)
python3 -m unittest discover -s tests -v
```

Each run returns a `run_id`; `run --run-id NAME` lets you choose it. Results are
written to `results/<run_id>/`, events to `logs/<run_id>/events.jsonl`, and
cached generations to `.cache/uars_rag/` when caching is enabled.

## Experiment workflow

The intended order for a real experiment is:

1. **Prepare or supply data** in the canonical format (see below).
2. **Make a calibration/test split** with `uars-rag split`. Never fit risk weights
   on test examples.
3. **Run on the calibration split** with calibration in `data.examples_path`.
4. **Fit risk weights** from the calibration evaluations:

   ```bash
   python3 -m uars_rag.cli calibrate \
     --evaluations results/<calib_run>/uars_rag/evaluations.jsonl \
     --out results/<calib_run>/risk_model.json \
     --folds 5
   ```

   Copy `weights` into `uncertainty.weights` in the config for the test run.
   Inspect `cross_fitted.ece`, `cross_fitted.brier`, `cross_fitted.auroc`, and
   the fold weights. The fit summary is saved next to the weights.
5. **Run on the held-out test split** with a new config and run id.
6. **Read `comparisons.json`** or use `uars-rag compare`. Treat a gain as
   credible only if the paired confidence interval excludes zero and the result
   survives the pre-registered multiple-comparison correction.

The automatic comparisons are `naive_rag` vs every other system, and `uars_rag`
vs `hybrid_rag`, `verification_rag`, `uncertainty_rag`, and `adaptive_rag`.
Report raw cost counts alongside the weighted cost; the default cost weights are
arbitrary and can be changed in `cost:`.

## Canonical data format

`corpus.jsonl` (one passage per line):

```json
{"id": "d1", "title": "Eiffel Tower", "text": "The Eiffel Tower is in Paris.", "metadata": {}}
```

`examples.jsonl` (one question per line):

```json
{"id": "q1", "dataset": "hotpotqa_dev", "question": "Where is the Eiffel Tower?",
 "answers": ["Paris"], "gold_passages": ["d1"], "gold_label": null,
 "task_type": "qa", "metadata": {}}
```

- `gold_passages` links to corpus IDs. Missing links are counted in the run
  manifest (`missing_gold_passage_links`).
- `answers` is used for containment QA accuracy; `answer_f1` is token F1.
- `gold_label` is kept for fact-verification datasets. Set `task_type` to
  `fact_verification` and put the label in `answers` (the FEVER converter does
  this) for label containment scoring.
- For unanswerable examples, use an `answers` entry such as
  `"Insufficient information"`; an abstention is scored correct only for those
  recognized unanswerable labels.

### Converters

Local, no-download conversion commands:

```bash
# HotpotQA: original JSON/JSONL or Hugging Face distractor Parquet
# (embedded context paragraphs become corpus passages)
python3 -m uars_rag.cli prepare --dataset hotpotqa \
  --input data/raw/hotpotqa/validation.parquet \
  --out data/processed/hotpotqa_mini --limit 12 --seed 13

# FEVER claims + FEVER wiki-pages JSONL file/directory
python3 -m uars_rag.cli prepare --dataset fever \
  --input data/raw/fever_claims.jsonl --wiki-pages data/raw/wiki_pages \
  --out data/processed/fever

# TruthfulQA has no retrieval corpus; supply one built separately
python3 -m uars_rag.cli prepare --dataset truthfulqa \
  --input data/raw/truthfulqa.jsonl --corpus data/processed/wiki_corpus.jsonl \
  --out data/processed/truthfulqa

# ASQA / ALCE ASQA: original ASQA JSON/Parquet, or ALCE JSON with top-k docs
python3 -m uars_rag.cli prepare --dataset asqa \
  --input data/raw/asqa/dev.parquet \
  --out data/processed/asqa_orig_mini --limit 4 --seed 13
python3 -m uars_rag.cli prepare --dataset alce-asqa \
  --input data/raw/alce/ALCE-data/asqa_eval_gtr_top100_reranked_oracle.json \
  --out data/processed/asqa_alce_mini --limit 4 --seed 13

# RAGTruth: official response.jsonl + source_info.jsonl
python3 -m uars_rag.cli prepare --dataset ragtruth \
  --input data/raw/ragtruth/response.jsonl \
  --source-info data/raw/ragtruth/source_info.jsonl \
  --out data/processed/ragtruth_test --limit 50 --split test --quality good

# Stratified calibration/test split (same corpus, separate example files)
python3 -m uars_rag.cli split --examples data/processed/hotpotqa/examples.jsonl \
  --out-dir data/processed/hotpotqa_split --calibration-fraction 0.5 --seed 13
```

`--limit` and `--seed` deterministically subsample large inputs. The converted
output is self-describing JSONL; a run manifest records SHA-256 hashes of the
corpus and example files it used.

Adapter notes:

- **HotpotQA** accepts the original list-of-dicts schema (`context` as a list of
  `[title, sentences]` pairs) and the Hugging Face Parquet schema (`context` as a
  dict of `title`/`sentences` lists).
- **ASQA** uses `qa_pairs[].short_answers` to build one `metadata.answer_groups`
  list per disambiguated answer, so the harness can report multi-answer
  coverage. ALCE items use their top-k `docs` as the corpus; original ASQA
  items use annotator `knowledge` and QA-pair `context`. Neither source has
  explicit gold passage IDs, so `gold_passages` is empty and citation quality is
  measured by claim support. Official ASQA correctness is **not** implemented;
  `answer_group_recall` is a harness proxy.
- **RAGTruth** writes `corpus.jsonl`, `examples.jsonl`, and an extra
  `ragtruth_claims.jsonl` with one row per response sentence (`label` = 1 when
  an annotated hallucination span overlaps the sentence, plus span types and
  `implicit_true` flags). QA source passages are split on `passage N:` markers;
  Summary and Data2txt sources become one document. The default filter is
  `--split test --quality good`; use `--split all` or `--quality all` to widen
  it, and `--exclude-implicit-true` to treat spans marked `implicit_true` as
  non-hallucinations. Every example keeps the gold response in
  `metadata.response`; `answers` is empty because RAGTruth is a
  hallucination-detection corpus, not an end-to-end QA benchmark.
- **Not included as converters yet:** QAMPARI/ELI5 and HaluEval.

## What is measured

Per system and per example, the evaluator writes:

- **Correctness**: normalized containment accuracy and token F1.
- **Claim support**: fraction of asserted claims supported by retrieved passages
  and, when gold passages exist, by gold passages. The unfaithful-claim rate is
  `1 - claim_faithfulness`. Gold-evidence unfaithful rate is the primary
  factuality number; retrieved-evidence unfaithful rate measures faithfulness.
- **Answer faithfulness**: all claims supported (retrieved/gold).
- **ASQA multi-answer coverage**: `answer_group_recall` is the mean fraction of
  distinct `answer_groups` hit by an answer, and `answer_group_full_coverage`
  is the fraction of examples where every group is hit. These are proxy metrics
  for long-form ASQA answers, not official ASQA correctness.
- **Citation quality**: micro citation precision and recall against supporting
  passages. A cited passage supports a claim only if its verifier support reaches
  the threshold and refutation stays below the threshold. These are harness
  definitions, not the official ALCE implementation.
- **Retrieval**: initial and final recall of gold passages, retrieval calls, and
  claim-targeted additional calls.
- **Effort/cost**: retrieval calls, edit calls, LLM calls, prompt/completion
  tokens, latency, rounds, and a configurable weighted cost. `cost` uses
  `retrieval_call`, `tokens_per_1k`, and `latency_per_second` weights from the
  config. Cost per correct answer includes all attempt costs.
- **Uncertainty/calibration**: AUROC, AUPRC, ECE (10 equal-width bins), Brier,
  risk-coverage at several coverages, and AURC over claims that carry confidence.
  The calibration label is gold support when gold evidence is available,
  otherwise retrieved support.
- **Abstention**: rate and coverage. Abstention is only available to `uars_rag`,
  and only when confidence is low and a retrieval/round/LLM budget is exhausted.

A question that raises an exception is recorded in `predictions.jsonl` with
`error`, counted in `n_errors`, and scored as incorrect rather than silently
dropped.

### Statistical comparisons

`comparisons.json` contains paired comparisons aligned by example ID:

- paired bootstrap (default 10,000 resamples) for metric differences,
  confidence intervals, and two-sided bootstrap p-values;
- exact two-sided McNemar test for binary outcomes;
- Holm-Bonferroni adjusted p-values across the comparison metric family.

`wilcoxon_signed_rank` is available in `uars_rag.stats` for non-normal paired
cost differences. Cost weights, thresholds, and the bootstrap seed are in the
resolved config and manifest.

## Real backends

`configs/full_local.yaml` is a template for the local stack. Install optional
dependencies and download the models once:

```bash
pip install -e ".[dense,hf]"
python3 -m uars_rag.cli run --config configs/full_local.yaml
```

- `retrieval.embedder: sentence_transformer` uses `sentence-transformers`.
- `retrieval.reranker: cross_encoder` uses a cross-encoder via `sentence-transformers`.
- `verification.backend: nli` and `evaluation.verifier: nli` use an NLI
  cross-encoder (`cross-encoder/nli-deberta-v3-small` by default).
- `generation.backend: hf` loads a local causal LM with `transformers`/`torch`;
  `load_in_4bit` requires a compatible bitsandbytes setup.
- `generation.backend: openai_compatible` calls an OpenAI-compatible
  `/chat/completions` endpoint using `OPENAI_BASE_URL` and `OPENAI_API_KEY` from
  the environment. Keys are never stored in configs or results.

### CPU real-stack validation

`configs/real_cpu.yaml` runs the real components on CPU: `BAAI/bge-small-en-v1.5`
embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking,
`cross-encoder/nli-deberta-v3-small` for internal and evaluator verification, and
`Qwen/Qwen2.5-0.5B-Instruct` for generation, claim decomposition, and claim
rewriting (`load_in_4bit: false`). It uses a 4-question HotpotQA subset chosen
from a 12-question deterministic sample:

```bash
.venv/bin/python -m uars_rag.cli prepare --dataset hotpotqa \
  --input data/raw/hotpotqa/validation.parquet \
  --out data/processed/hotpotqa_mini --limit 12 --seed 13
# select 4 example ids from the mini sample into hotpotqa_validation4
.venv/bin/python -m uars_rag.cli run --config configs/real_cpu.yaml \
  --run-id real_cpu_validation
```

The run (`results/real_cpu_validation`, about 11.5 minutes on 4 CPU cores)
finished all six systems with `n_errors = 0`. Observed summary:

```
system            acc    unf_gold  unf_ret  citP   citR   retr   edit   cost
naive_rag         0.750  0.769     0.692    0.000  0.000  1.000  0.000  3.198
hybrid_rag        0.500  0.500     0.500    0.000  0.000  1.000  0.000  3.116
verification_rag  0.500  0.250     0.250    0.000  0.000  1.000  2.000  4.871
uncertainty_rag   0.500  0.250     0.250    0.000  0.000  1.000  2.000  4.926
adaptive_rag      0.500  0.375     0.250    0.000  0.000  3.000  2.750  7.986
uars_rag          0.250  0.200     0.000    0.000  0.000  2.000  2.000  5.975
```

`uars_rag` abstained on 2 of 4 questions, which lowers its accuracy and coverage
on this tiny sample. All paired comparisons have `n = 4` and Holm-adjusted
p-values near or equal to 1.0. These numbers are a plumbing and failure audit,
not evidence for or against the method.

Validation found and fixed these integration failures:

- NLI inputs were reversed (claim first, passage second); the cross-encoder
  expects premise first and hypothesis second.
- Long passages made the small NLI model return neutral for exact supporting
  sentences. The verifier now scores passage sentences in one batch and keeps
  the strongest supporting or contradicting sentence judgment.
- The evaluator let a contradiction from one passage veto a different passage
  that supported the claim; support is now judged per passage.
- LLM decomposition kept square brackets in `cited_ids`; citation IDs are now
  normalized before matching corpus IDs.
- The citation prompt contained a placeholder example that the small model
  copied into its answer; the placeholder was removed.
- The sentence splitter split at initials such as `J.` in `J. K. Rowling` and
  common abbreviations such as `Dr.` and `U.S.`; these now stay in one sentence.
- Generation cache keys omitted the prompt text, so prompt changes could reuse
  stale answers. Prompt text is now part of the cache key.
- `torch_dtype` is deprecated in `transformers` 5.27; the HF loader now uses
  `dtype="auto"`.

Remaining limits of this validation:

- Qwen2.5-0.5B-Instruct is very small. It still cites passage titles (for
  example `[Out Traveler]`) instead of corpus IDs, so citation precision and
  recall are 0, and its LLM claim decomposition sometimes returns titles or
  incomplete claims. A larger instruction-tuned model is needed for meaningful
  output quality.
- Calibration weights were not fitted for the real stack, and risk scores for
  `uars_rag` are therefore uncalibrated.
- `configs/full_local.yaml` (7B model, 4-bit quantization) and the
  `openai_compatible` backend were **not** run here. 4-bit loading also needs a
  compatible bitsandbytes/CUDA setup.
- Model revisions are not pinned yet; pin them in the config for publication.
- The API, NLI, sentence-transformer, and cross-encoder code paths now have real
  CPU runs, but only for this single small sample and seed.

## Result artifacts

```
results/<run_id>/
  manifest.json              # config, hashes, environment, data counts, command
  config.resolved.json       # complete resolved configuration
  summary.json               # aggregate metrics per system
  comparisons.json           # paired comparisons when enabled
  <system>/
    predictions.jsonl        # answer, retrieval/edit decisions, usage, claims
    evaluations.jsonl        # per-claim support, citations, calibration labels
    per_example.jsonl        # flat per-example metrics (for statistics)
    metrics.json             # aggregate metrics for this system
logs/<run_id>/events.jsonl   # append-only run events
.cache/uars_rag/             # content-addressed generation cache
```

Cache hits return the original call/token/latency values, so cache state does
not change reported costs. The generation cache key includes the full prompt
text, so prompt-template changes do not reuse old answers. For clean latency
measurements, disable the cache or use a fresh cache directory. Every run
manifest includes Python/platform details
and SHA-256 hashes of the dataset files; config hashes make accidental config
drift visible.

## Known limitations

- The smoke stack is intentionally weak and offline. It is not a test of the
  research hypothesis.
- Sentence-level claim decomposition is a fallback, not atomic fact
  decomposition. Use `claims.backend: llm` and report decomposition quality in a
  paper; verify the decomposition on a sample.
- The lexical verifier and hashing embedder are deterministic heuristics designed
  for unit tests and smoke checks. They are not NLI and not a semantic retriever.
- The evaluator uses the same kind of verifier that some systems use internally;
  the audit trail in `evaluations.jsonl` exists so that a human sample and a
  stronger judge can be added. No claim-label human annotation is included.
- Retrieval-evidence faithfulness and gold-evidence factuality are reported
  separately, but gold labels are only as good as the supplied canonical data.
- The metric for "cost per correct answer" includes all attempts, including
  abstentions and failures. Report per-dataset numbers, abstention rate, and raw
  counts alongside it.
- No result here establishes that `uars_rag` beats `adaptive_rag` or any other
  baseline. That is an empirical question for the test split.
- The 4-question CPU validation is a smoke-level real-stack audit. Its small
  generator model, unfitted risk weights, and single seed prevent comparative
  conclusions.

## Code map

- `uars_rag/config.py`: typed YAML config, validation, deterministic config hash.
- `uars_rag/data.py`, `uars_rag/datasets.py`: canonical JSONL, sampling, splits, converters.
- `uars_rag/retrieval.py`: BM25, dense (hashing/sentence-transformer), hybrid RRF, rerankers.
- `uars_rag/generation.py`: extractive stub, HF and OpenAI-compatible backends, caching.
- `uars_rag/claims.py`: sentence and LLM claim decomposition.
- `uars_rag/verification.py`: lexical and NLI verifiers with score caching.
- `uars_rag/uncertainty.py`: noisy-OR support/contradiction, four signals, logistic risk model.
- `uars_rag/controller.py`: priority, gates, budgets, marginal-benefit stop, claim query.
- `uars_rag/systems.py`: single-pass baselines and the configurable claim-correction ladder.
- `uars_rag/evaluate.py`, `uars_rag/metrics.py`, `uars_rag/stats.py`: evaluation and statistics.
- `uars_rag/calibration.py`: cross-fitted calibration of the risk combiner.
- `uars_rag/tracking.py`, `uars_rag/experiment.py`, `uars_rag/cli.py`: manifests, cache, orchestration, CLI.
- `tests/`: offline unit tests covering retrieval, claims, verification, systems, metrics, statistics, data conversion, calibration, tracking, and an end-to-end smoke run.
