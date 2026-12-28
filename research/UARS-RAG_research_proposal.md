# UARS-RAG: Uncertainty-Aware Retrieval and Self-Correction for Retrieval-Augmented Generation

**A research proposal and technical foundation**

Date: 2026-12-28

---

## 0. How to read this document

This document is a research proposal, not a finished paper. It has three kinds of statements, marked where it matters:

- **[Verified]** — a claim backed by a primary source that was checked during this research. The link is given.
- **[Hypothesis]** — our own reasoned proposal. It is not yet tested.
- **[Estimate]** — a number or cost that we computed or estimated, not measured.

No experimental result in this document is invented. Where we could not verify a figure, we say so. Most numbers from the baseline papers below are reported as the papers report them; we did not re-run them.

---

## 1. Executive research summary

Retrieval-Augmented Generation (RAG) reduces hallucination by giving a language model (LLM) external evidence. It does not remove hallucination. A RAG system can retrieve the wrong passage, retrieve a relevant but incomplete passage, or generate a claim that the passage does not support.

Several strong systems already attack parts of this problem:

- **Self-RAG** [Verified] trains the generator to emit reflection tokens that decide when to retrieve and whether a passage supports a claim (Asai et al., ICLR 2024).
- **CRAG** [Verified] scores retrieved documents with a small evaluator and corrects, refines, or replaces them (Yan et al., arXiv 2024).
- **Adaptive-RAG** [Verified] routes a query to a simple, medium, or complex retrieval pipeline using a query-complexity classifier (Jeong et al., NAACL 2024).
- **DRAGIN / FLARE** [Verified] trigger retrieval during generation from real-time information need (Su et al., ACL 2024; Jiang et al., EMNLP 2023).
- **Claim-level post-correction** methods (RARR, CoVe, RAC, ARE) [Verified] decompose an answer into atomic facts, check them against evidence, and edit only the wrong parts (Gao et al., ACL 2023; Dhuliawala et al., Findings ACL 2024; Li & Flanigan, Findings EMNLP 2025; Yan et al., IEEE 2025).

What is **not** yet solved is the coupling of these pieces at the **claim level**, inside one decision loop:

1. Estimate uncertainty **per atomic claim**, not per answer.
2. Use that estimate to decide **which claim** needs more evidence and **what query** to issue.
3. Correct **only** the claims that need correction, with **source attribution**, without regenerating the whole answer.
4. **Stop** when evidence is sufficient or a cost budget is reached.
5. Keep the final answer **calibrated**, so a confidence score is meaningful.

The research question is:

> Can claim-level, uncertainty-guided adaptive retrieval with selective self-correction reduce hallucination in RAG more than answer-level adaptive or corrective RAG, at equal or lower retrieval and latency cost?

Our proposal, **UARS-RAG** (provisional name), is a modular inference-time architecture with an explicit uncertainty function per claim, a retrieval controller that targets the highest-risk claim, a selective correction engine, and a cost-aware stopping rule. It requires no fine-tuning of the generator, so it can run on top of any instruction-tuned LLM and any retriever.

**Main contribution hypothesis (to be tested, not claimed as fact):** the combination of (a) claim-level uncertainty that merges evidence-based and model-based signals and (b) a cost-aware controller that retrieves and edits per claim can match or beat answer-level adaptive and corrective RAG on factuality and calibration while using fewer retrieval calls and fewer regenerated tokens. This is a hypothesis. The literature already contains close partial work (Section 5), so the novelty must be narrowed carefully (Section 13).

---

## 2. Literature review

### 2.1 Traditional RAG

- **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.** Lewis et al., NeurIPS 2020. [Verified] Introduces RAG: a seq2seq generator conditioned on passages from a dense Wikipedia index, with two formulations (same passage for the whole sequence, or different passages per token). It is the origin of the "retrieve then generate" pattern and the baseline all later systems compare against. Limitation: retrieval is fixed to the input query; there is no check that the answer is supported.

### 2.2 Self-reflective and self-RAG

- **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.** Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi. ICLR 2024 (oral). arXiv:2310.11511. [Verified] Trains the generator to emit reflection tokens: `Retrieve` (when to retrieve), `ISREL` (is the passage relevant), `ISSUP` (is the claim supported), `ISUSE` (is the output useful). At inference, a threshold on the retrieve-token probability controls retrieval frequency, and a critique-guided beam search ranks candidate segments. Datasets include PopQA, TriviaQA, PubHealth, ARC-Challenge, biography generation (FActScore), and ALCE-ASQA. Reported results (verified from Table 2): Self-RAG 13B reaches PopQA 55.8 and PubHealth 74.5, and 70.3 ASQA citation precision. Limitations (from the paper and later analyses): it needs a trained critic and a fine-tuned generator; citation precision improved more than citation recall (71.3 vs 76.6 for retrieval-augmented ChatGPT on ASQA); the critic's labels are distilled from GPT-4, so it inherits label noise; the retriever is frozen; critique-guided beam search costs more decoding than plain greedy decoding; and the retrieve decision alone can hurt if it is forced to retrieve only when predicted (reported ablation shows a large PopQA drop with a hard retrieve constraint).
- **Chain-of-Verification (CoVe).** Shehzaad Dhuliawala, Mojtaba Komeili, Jing Xu, Roberta Raileanu, Xian Li, Asli Celikyilmaz, Jason Weston. Findings of ACL 2024, pp. 3563–3578. DOI 10.18653/v1/2024.findings-acl.212. [Verified] Drafts an answer, plans verification questions, answers them independently to avoid bias, then writes a revised answer. Reduces hallucination on list-based, closed-book, and long-form tasks. Limitation: works on answer-level verification questions; independent answering does not by itself retrieve external evidence; extra LLM calls per question.

### 2.3 Corrective RAG

- **Corrective Retrieval Augmented Generation (CRAG).** Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling. arXiv:2401.15884 (2024). [Verified] A small retrieval evaluator (T5-large in the original) scores each retrieved document and classifies retrieval as Correct, Incorrect, or Ambiguous. Correct → decompose-then-recompose the documents into focused "knowledge strips"; Incorrect → discard and fall back to web search; Ambiguous → mix both. It is plug-and-play (no generator retraining). Limitation: the evaluator is trained for the task and domain; the web fallback depends on an external search API and the changing web; the correction acts on the retrieved context, not on the generated claims; and evaluation covers QA/fact-verification tasks, not claim-level attribution within long answers.

### 2.4 Adaptive RAG

- **Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs through Question Complexity.** Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju Hwang, Jong C. Park. NAACL 2024. arXiv:2403.14403. [Verified] A small classifier predicts the complexity of a query and routes it to no-retrieval, single-step retrieval, or multi-step retrieval. Labels are collected automatically from the outcomes of models on the training questions. Limitation: one routing decision per query, made before generation; the classifier must be trained; it does not adapt mid-answer.
- **FLARE: Active Retrieval Augmented Generation.** Zhengbao Jiang et al. EMNLP 2023. [Verified] Predicts the next sentence; if the prediction is low-confidence (low token probability), it uses the predicted sentence as a query and retrieves. Limitation: trigger is based on model confidence only, which is known to be poorly calibrated.
- **DRAGIN: Dynamic Retrieval Augmented Generation based on the Real-time Information Needs of LLMs.** Weihang Su, Yichen Tang, Qingyao Ai, Zhijing Wu, Yiqun Liu. ACL 2024 (oral). arXiv:2403.10081. [Verified] Uses attention weights and token entropy to detect when retrieval is needed during generation, then forms a query from the tokens with the most "semantic contribution." No fine-tuning. Limitation: attention/entropy signals depend on the model; retrieval is still at generation time, not claim verification; and stopping is by design parameters.
- **SeaKR: Self-aware Knowledge Retrieval for Adaptive RAG.** Zijun Yao et al. ACL 2025. arXiv:2406.19215. [Verified] Estimates "self-aware uncertainty" from hidden states across multiple samples (Gram determinant), triggers retrieval on high uncertainty, re-ranks retrieved snippets by uncertainty reduction, and selects reasoning strategies. Reported to improve multi-hop F1 over DRAGIN and IRCoT. Limitation: needs hidden states, hence white-box access to the LLM; no claim-level correction.
- **QuCo-RAG** (Findings ACL 2026) [Verified] and **UA-RAG** / **TF-RAG** / **D²-RAG** / **CONFRAG** (2026 venues) [Verified as papers exist, from venue pages] show an active 2025–2026 trend toward uncertainty-gated retrieval switching. These are close to part of our proposal (see Section 5).

### 2.5 Agentic, graph, modular RAG

- **CRITIC: LLMs Can Self-Correct with Tool-Interactive Critiquing.** Gou et al., ICLR 2024. [Verified] LLM interacts with external tools (search, code) to verify and edit its output. Limitation: tool calls and iterations raise cost; relies on the LLM to decide when to stop.
- **Auto-RAG** (arXiv 2411.19443) [Verified] and the broader agentic-RAG line let an agent autonomously decide when and what to retrieve. Limitation noted in the paper: agentic loops cost more inference.
- **Survey evidence** [Verified]: a 2026 multi-hop survey (ACL GroundLM 2026) notes that stop/continue criteria and next-step control are often left implicit and are hard to compare across systems. This supports our interest in an explicit cost-aware stopping rule.

### 2.6 Multi-hop retrieval

- **IRCoT: Interleaving Retrieval with Chain-of-Thought Reasoning.** Yogatama? No — authors: Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal. ACL 2023. [Verified] Interleaves retrieval with reasoning steps; reports up to 21 points retrieval recall and up to 15 F1 on HotpotQA, 2WikiMultihopQA, MuSiQue, IIRC. Limitation: needs a multi-step chain-of-thought; retrieval is per reasoning step, not per claim.
- Datasets: **HotpotQA** (Yang et al., EMNLP 2018) [Verified]: 113k Wikipedia QA pairs with sentence-level supporting facts, multi-hop. **MuSiQue** [Verified in secondary sources] is the harder multi-hop benchmark.

### 2.7 Hallucination detection, faithfulness, factuality

- **FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long-Form Generation.** Sewon Min et al., EMNLP 2023. [Verified] Breaks a generation into atomic facts and computes the fraction supported by a reliable source. This is the template for our claim decomposition and claim-level metric.
- **RAGTruth: A Hallucination Corpus.** Niu et al., ACL 2024. [Verified] ~18,000 naturally generated responses from several LLMs under RAG, manually annotated at word level for hallucination. Shows a small fine-tuned detector can compete with GPT-4 prompting.
- **HaluEval.** Junyi Li et al., EMNLP 2023. [Verified] 35,000 hallucinated/normal samples across QA, dialogue, summarization, and general queries.
- **TruthfulQA.** Stephanie Lin, Jacob Hilton, Owain Evans, ACL 2022. [Verified] 817 questions over 38 categories designed so that humans answer falsely from misconception. Measures truthfulness and informativeness.
- **RAGChecker.** Ru et al., NeurIPS 2024 (Datasets & Benchmarks). [Verified] Fine-grained diagnostic metrics for retriever and generator; better correlation with human judgment than earlier metrics.
- **GaRAGe.** Findings ACL 2025. [Verified] 2,366 questions with human-curated grounding annotations; shows models over-summarize and rarely deflect when no relevant grounding exists (at most 31% true positive deflection rate reported).
- **FRANQ** (Fadeeva et al., Findings ACL 2026) [Verified] distinguishes **factuality** (true in the world) from **faithfulness** (supported by the retrieved context) and applies separate uncertainty quantification to each. This is directly relevant: a correct claim that the passage does not state is unfaithful, not false.
- **Semantic Entropy.** Farquhar, Kossen, Kuhn, Gal, *Nature* 620 (2024). [Verified] Estimates uncertainty over the *meaning* of sampled answers (clustering by bidirectional NLI) instead of token sequences. Reports mean AUROC 0.790 across 30 task/model pairs vs 0.691 for naive entropy, 0.698 for P(True), 0.687 for an embedding-regression baseline. Limitation: targets "confabulations" (random errors), not consistent errors; requires multiple samples; clustering needs an NLI model.

### 2.8 Evidence attribution, citation verification

- **ALCE: Enabling LLMs to Generate Text with Citations.** Tianyu Gao, Howard Yen, Jiatong Yu, Danqi Chen. EMNLP 2023. [Verified] Benchmark (ASQA, QAMPARI, ELI5) and automatic metrics for fluency, correctness, and citation quality (citation precision, citation recall, citation F1). This is our main citation-quality evaluation.
- **RARR: Researching and Revising What LLMs Say.** Luyu Gao et al. ACL 2023. arXiv:2210.08726. [Verified] Post-hoc question generation → retrieval → agreement gate → edit, preserving style. It edits text to be supported by evidence and produces an attribution report. Limitation: many retrieval calls (one per generated question), cascaded edits can introduce new errors (this limitation is also stated by RAC, Li & Flanigan 2025).

### 2.9 Claim-level correction

- **RAC: Efficient LLM Factuality Correction with Retrieval Augmentation.** Changmao Li, Jeffrey Flanigan. Findings EMNLP 2025. [Verified] Decomposes output into atomic facts, verifies and corrects each against retrieved content, then revises the output. Reports up to 30% improvement over LLM baselines on three factuality datasets, up to 40× lower latency, and up to 7× fewer tokens than prior post-correction methods. Limitation: correction runs after an answer exists; it does not decide *whether to retrieve more* per claim with a budget.
- **ARE: Atomic fact decomposition-based Retrieval and Editing** (IEEE 2025). [Verified] Decomposes long-form answers into atomic facts and retrieves per fact to edit. Limitation: focuses on post-hoc editing with a search engine; not uncertainty-gated.
- **CoV-RAG** (Findings EMNLP 2024) [Verified] integrates verification into RAG with scoring, judging, and rewriting.

### 2.10 Selective prediction and calibration

- **Selective classification / risk–coverage.** El-Yaniv & Wiener, JMLR 2010; Geifman & El-Yaniv, ICML 2019 (SelectiveNet). [Verified] A predictor can abstain; we trade coverage for lower risk. This frames our abstention and confidence output.
- **Calibration.** Guo et al., ICML 2017 (expected calibration error) is the standard; ECE measures the gap between predicted confidence and observed accuracy. [Verified as standard concept from the cited survey: "A Survey of Confidence Estimation and Calibration in LLMs," NAACL 2024.]
- **QuCo-RAG** (Findings ACL 2026) [Verified] argues that model-internal signals (logits, entropy) are unreliable because LLMs are ill-calibrated and overconfident on errors, and instead uses pre-training corpus statistics (Infini-gram) to quantify uncertainty. This is a direct challenge to any purely model-confidence design, and we must answer it in our uncertainty function.

---

## 3. Comparison matrix

Legend: ● yes, ◐ partial, ○ no, — not applicable. This matrix summarizes mechanisms as reported in the cited papers. It is our reading, not a re-implementation.

| Paper | Retrieval strategy | Hallucination detection | Uncertainty estimation | Claim-level verification | Adaptive retrieval | Self-correction | Stopping mechanism | Main limitation |
|---|---|---|---|---|---|---|---|---|
| Lewis 2020 (RAG) | Dense top-k, fixed per query | ○ | ○ | ○ | ○ | ○ | Fixed k | No support check |
| Self-RAG (2024) | Trained `Retrieve` token | ◐ LLM-as-critic tokens (`ISSUP`) | ◐ token probability threshold | ◐ segment-level support | ● (segment) | ○ (critique, re-rank) | Threshold + max segments | Needs fine-tuned generator + critic; high decoding cost |
| CRAG (2024) | Dense + evaluator; web fallback | ◐ document-level relevance | ◐ 3-way confidence band | ○ | ◐ document-level | ● context refine/replace | Evaluator thresholds | Evaluator is domain-trained; acts on context, not claims |
| Adaptive-RAG (2024) | Route: none / 1-step / multi-step | ○ | ○ (complexity classifier) | ○ | ● query-level | ○ | Fixed route | One decision before generation |
| FLARE (2023) | Retrieve when predicted sentence is low-confidence | ◐ confidence | ◐ token probability | ○ | ● token/sentence | ● implicit | Threshold + max retrieval | Confidence is uncalibrated |
| DRAGIN (2024) | Trigger from attention + entropy; query from high-contribution tokens | ◐ entropy | ◐ token entropy | ○ | ● real-time | ○ | Threshold + max retrieval | Model-dependent signals |
| SeaKR (2025) | Self-aware uncertainty from hidden states | ◐ hidden-state inconsistency | ● Gram determinant | ○ | ● | ◐ via re-ranking | Threshold | Needs hidden states (white-box) |
| CoVe (2024) | Optional (verification questions) | ◐ self-generated Q&A | ○ | ◐ question-level | ○ | ● rewrite | Fixed # questions | No external evidence unless search added |
| RARR (2023) | Query per generated question | ◐ agreement gate | ○ | ◐ aspect-level | ○ | ● edit | Fixed pipeline | Many retrieval calls; cascaded edits |
| RAC (2025) | Per-atomic-fact retrieval | ◐ verifier | ○ | ● atomic fact | ◐ retrieval on big errors | ● atomic edit | Fixed pipeline | Not uncertainty/budget gated |
| ARE (2025) | Per-atomic-fact search | ◐ verifier | ○ | ● atomic fact | ○ | ● edit | Fixed pipeline | Post-hoc only; no budget controller |
| FRANQ (2026) | Uses RAG output | ● separate factuality/faithfulness UQ | ● conditional UQ | ● claim | ○ | ○ | — | Detection only, no correction loop |
| Semantic Entropy (2024) | — | ● confabulation detector | ● semantic entropy | ◐ (claims noted as possible) | ○ | ○ | — | Needs N samples + NLI; misses consistent errors |
| VICTOR (2026, ScienceDirect) | BM25 per claim | ◐ | ● token entropy from logprobs | ● claim-level | ◐ uncertainty-routed depth | ● revision + abstention | Thresholds | Uses token entropy (criticized as uncalibrated); single corpus |
| SURE-RAG (2026, arXiv) | Set-level evidence | ◐ sufficiency | ● uncertainty features | ● claim-level planned | ◐ selective abstain | ○ | Selective score | Main experiments short-answer; long-form left future |

---

## 4. Research gaps

Each gap is classified as: **Established** (shown by existing work), **Partially addressed**, **Hypothesis**, or **Potentially novel**.

### Gap 1 — Claim-level uncertainty is mostly model-internal and uncalibrated. **[Established]**
- Problem: model token probabilities are poorly calibrated; QuCo-RAG (2026) and the calibration survey (NAACL 2024) show overconfidence on errors. Semantic entropy needs many samples and is not per-claim by default.
- Partially addressed by: Semantic entropy (2024), FRANQ (2026), SeaKR (2025), VICTOR (2026).
- Fail to solve: a single weak signal (logprobs or entropy) cannot separate "model is unsure" from "evidence is missing" from "sources conflict."
- Solution: combine model, evidence, retrieval, and consistency signals per claim, and calibrate the combined score on held-out data.
- Test: measure AUROC, AUPRC, ECE, Brier on claim-level hallucination labels (RAGTruth, FRANQ-style data). Compare each signal and their combination.

### Gap 2 — Adaptive retrieval decides per query or per token, not per claim. **[Partially addressed]**
- Problem: Adaptive-RAG, FLARE, DRAGIN, SeaKR choose a route or trigger for the whole query/generation.
- Partially addressed by: SURE-RAG (claim-level planned), VICTOR (claim-level routing).
- Fail to solve: in a long answer, only 1–2 claims may need retrieval; answer-level retrieval wastes budget on already-supported claims.
- Solution: rank claims by risk and retrieve only for the top claims.
- Test: compare total retrieval calls and tokens at equal factuality against answer-level routing.

### Gap 3 — No explicit, cost-aware stopping rule for retrieval + correction. **[Established]**
- Problem: most systems use fixed `max_iterations` or a threshold. The 2026 multi-hop survey notes stop/continue criteria are often implicit.
- Solution: a stopping rule that compares expected marginal reduction in claim risk to the remaining budget (cost-sensitive decision theory).
- Test: plot factuality vs cost (retrieval calls, tokens, latency) as the budget varies; check whether the rule sits on the Pareto frontier.

### Gap 4 — Selective correction can introduce new hallucinations. **[Partially addressed]**
- Problem: RARR's own limitation (cascaded edits) and RAC acknowledge correction risk. Edits can fix one claim and break another, or add unsupported text.
- Solution: after correction, re-verify the whole answer and keep the previous draft if the new one is worse (a monotone acceptance rule).
- Test: measure "newly introduced unsupported claims" per edit; report net factuality change, not gross.

### Gap 5 — Evaluation conflates factuality and faithfulness. **[Established]**
- Problem: FRANQ (2026) shows methods label true-but-unsupported claims as hallucinations.
- Solution: report two separate rates — unfaithful (not supported by context) and factually false — plus citation correctness.
- Test: dual-annotated evaluation sets.

### Gap 6 — Uncertainty and evidence conflict are not handled together. **[Hypothesis]**
- Problem: when two retrieved sources disagree, a relevance score is often high, but the claim is not resolvable. No standard signal for "conflicting evidence."
- Solution: a contradiction probability from NLI across claim–evidence pairs; treat high contradiction as "needs targeted retrieval / abstain," not "confident."
- Test: construct or use conflict subsets (e.g., outdated-vs-current facts) and measure detection rate.

### Gap 7 — No calibrated answer-level confidence from claim-level confidence. **[Hypothesis]**
- Problem: systems output answers without trustworthy confidence. Claim-level scores need aggregation (e.g., min or noisy-OR).
- Solution: aggregate claim scores into answer confidence; calibrate; report selective risk vs coverage.
- Test: ECE, Brier, risk-coverage curves.

### Gap 8 — Retrieval queries are not generated from the *claim* that failed. **[Partially addressed]**
- Problem: DRAGIN builds queries from high-contribution tokens; RARR builds questions from the whole text.
- Solution: generate a focused query from the unsupported atomic claim (entity + predicate + missing slot), optionally with a "hop" entity from partial evidence.
- Test: compare retrieval recall for the target claim vs query-expansion baselines at fixed k.

### Gap 9 — Redundant retrieval loops (same evidence repeatedly). **[Established as a failure mode]**
- Problem: an agent can re-retrieve the same passage. There is no standard deduplication/novelty check.
- Solution: track seen document IDs and have a novelty penalty in the controller; stop if no new evidence.
- Test: count duplicate retrievals and wasted calls.

### Gap 10 — Over-cautious abstention. **[Partially addressed]**
- Problem: GaRAGe shows models rarely deflect; selective systems can over-abstain and lose coverage.
- Solution: abstain only when both uncertainty is high and budget is exhausted; report coverage alongside risk.
- Test: coverage–risk curve and false-abstention rate.

### Gap 11 — White-box vs black-box uncertainty. **[Established]**
- Problem: SeaKR, DRAGIN need hidden states; many deployments use API LLMs.
- Solution: a black-box variant using sampling-based claim uncertainty (self-consistency / semantic entropy on claim questions) + NLI evidence signals; a white-box variant adds logits.
- Test: compare black-box and white-box variants for accuracy vs cost.

### Gap 12 — No unified benchmark for claim-level adaptive self-correction. **[Potentially novel]**
- Problem: existing benchmarks measure QA accuracy or long-form factuality, not the *trajectory* (retrieval calls per claim, edits, stopping).
- Solution: release a protocol/dataset that logs claim decisions, with cost metrics; or at minimum a reproducible harness over existing datasets.
- Test: reproducibility of the harness on two model families.

---

## 5. Related work that limits our novelty (honest positioning)

We must not claim "first claim-level uncertainty-guided adaptive retrieval." As of late 2026 there are close partial works:

- **VICTOR** (Stephen & Vignesh, *Computers and Electrical Engineering*, 2026) [Verified] — claim-level verification with uncertainty-guided routing, BM25 corpus, token entropy, revision, and abstention on FEVER/HaluEval/TruthfulQA. This overlaps Modules 4–8.
- **SURE-RAG** (Qiu et al., arXiv 2026) [Verified] — sufficiency and uncertainty-aware evidence verification with a claim-level plan and selective answering. Overlaps Modules 5–6 and 10.
- **FRANQ** (Fadeeva et al., Findings ACL 2026) [Verified] — faithfulness-aware uncertainty for RAG fact-checking. Overlaps Module 6 and 9.
- **RAC** (Li & Flanigan, Findings EMNLP 2025) [Verified] — atomic-fact correction with retrieval, efficient. Overlaps Modules 7–8.
- **FACTOR** (arXiv 2026) [Verified] — risk-aware adaptive verification by claim-level uncertainty. Overlaps Modules 5–7.

**Implication:** the defensible contribution is not any single module. It is the **joint controller**: a calibrated multi-signal claim-risk estimate + a cost-aware stopping rule + a monotone selective-correction loop that is evaluated *with cost metrics and calibration*, on a reproducible black-box stack. The specific novelty to test is whether the *stopping rule and monotone acceptance* give better factuality-per-cost than VICTOR/RAC/SURE-RAG at equal budgets. If the experiments show no gain, the honest conclusion is that simpler claim-level correction (RAC) is enough, and we should report that.

---

## 6. Formal problem definition

Let a question be $q$ with a retrieval corpus $\mathcal{D}$. A generator $G$ produces an answer $a$.

We decompose $a$ into $m$ atomic factual claims $C(a)=\{c_1,\dots,c_m\}$. Non-factual sentences (opinions, instructions) are marked and excluded from verification.

Each claim has:
- a source span in the original answer,
- a set of evidence passages $E(c_i)$ retrieved so far,
- a verification relation $r_i \in \{\text{supported}, \text{refuted}, \text{unrelated}\}$ per (claim, passage) pair.

We define the following quantities (all in $[0,1]$ unless stated):

1. **Claim uncertainty** $U(c_i)$ — probability that the claim is not correctly supported, see Section 7.
2. **Evidence sufficiency** $S(c_i)$ — $1 - U_{\text{evidence}}(c_i)$; grows as independent supporting passages accumulate.
3. **Contradiction probability** $K(c_i)$ — NLI-based probability that retrieved evidence refutes the claim.
4. **Retrieval priority** $P(c_i)$ — the order in which claims are considered for more retrieval.
5. **Correction necessity** $N(c_i)$ — a binary/continuous decision: does this claim need an edit?
6. **Cost** $\kappa$ — a scalar combining retrieval calls, generation tokens, and latency weight.

The goal: choose a policy $\pi$ that for each question picks a sequence of (claim, query, retrieve, verify, edit) actions, and a final answer $a^*$, to maximize expected faithfulness while keeping expected cost $\le B$.

Formally:

$$
\max_{\pi} \; \mathbb{E}_{q}\Big[ \underbrace{\frac{1}{m}\sum_{i=1}^{m} \mathbf{1}[\text{claim } c_i \text{ faithful}]}_{\text{claim fidelity}} \;-\; \lambda \, \mathbb{E}[\kappa(\pi)] \Big]
\quad \text{s.t. } \mathbb{E}[\kappa] \le B.
$$

This is a constrained sequential decision problem. We solve it with a greedy, myopic cost-benefit rule (Section 7.4) because full lookahead is intractable with an LLM in the loop.

---

## 7. Mathematical framework

All formulas below are **candidate hypotheses** to be calibrated and tested. None is assumed correct.

### 7.1 Claim-level uncertainty

Let the four signals be:

- $U_{\text{model}}(c_i)$: model uncertainty. Options: normalized token entropy of the claim span, or $1-$mean self-consistency agreement across $K$ samples, or semantic-entropy-style disagreement on claim questions.
- $U_{\text{evidence}}(c_i)$: evidence uncertainty $= 1 - S(c_i)$, where $S$ is coverage of supporting passages.
- $U_{\text{retrieval}}(c_i)$: retrieval uncertainty, e.g. $1 - \max_{d \in E(c_i)} \text{rel}(c_i,d)$, or low retrieval score.
- $U_{\text{consistency}}(c_i)$: inconsistency across sources $= K(c_i)$ (contradiction) plus disagreement among top passages.

Candidate function:

$$
U(c_i) = \sigma\!\Big( w_0 + w_1 U_{\text{model}} + w_2 U_{\text{evidence}} + w_3 U_{\text{retrieval}} + w_4 U_{\text{consistency}} \Big),
$$

where $\sigma$ is a sigmoid and $w$ are learned by logistic regression on a calibration set of claim-level labels (supported / not supported). This keeps the combination interpretable and avoids a heavy learned estimator.

**Assumption:** the four signals are roughly conditionally independent given the claim label. We will test this assumption (correlation analysis) and, if it fails, use a small gradient-boosted model or a 2-layer MLP.

**Calibration:** fit $w$ on a held-out split, then apply temperature scaling or isotonic regression on another split to reduce ECE. Use cross-fitting to avoid optimism.

**Alternatives to investigate:**
- Bayesian: treat $P(\text{faithful} \mid c_i, E)$ with a Beta posterior over NLI support counts (a simple conjugate model).
- Semantic entropy across sampled claim questions.
- Conformal prediction to get distribution-free abstention thresholds.

### 7.2 Evidence sufficiency

Let $S(c_i) = 1 - \prod_{d \in E(c_i)} \big(1 - s(c_i,d)\big)$, where $s(c_i,d) = P(\text{supported} \mid c_i,d)$ from an NLI verifier (noisy-OR). This treats independent supporting passages as accumulating evidence. We cap the product at a maximum of top-$k$ passages to avoid saturation from duplicates.

### 7.3 Contradiction probability

$K(c_i) = 1 - \prod_{d \in E(c_i)} \big(1 - k(c_i,d)\big)$, where $k(c_i,d)=P(\text{refuted}\mid c_i,d)$.

High $K$ means sources disagree → do not just add more similar evidence; retrieve for a resolving source or abstain.

### 7.4 Retrieval priority

$$
P(c_i) = U(c_i) \cdot \big(1 - S(c_i)\big) \cdot \big(1 + \alpha K(c_i)\big) \cdot \text{gain\_est}(c_i) \cdot \frac{1}{1+\text{tries}(c_i)}.
$$

The last factor is a novelty/diminishing-returns term: a claim that already failed to improve after retrieval gets lower priority (prevents loops). `gain_est` is the expected reduction of $U$ if evidence is found; a cheap proxy is 1 for claims with at least one relevant-looking passage available, else 0.5.

### 7.5 Correction necessity

$N(c_i) = \mathbf{1}\big[ U(c_i) > \tau_U \;\land\; S(c_i) < \tau_S \;\lor\; K(c_i) > \tau_K \big]$.

Equivalently, a claim needs correction when it is uncertain/unsupported or contradicted. Thresholds are tuned on validation data to trade precision of "needs correction" against over-editing.

### 7.6 Adaptive retrieval policy

$$
R(c_i) = \mathbf{1}\Big[ P(c_i) > \tau_P \;\land\; \text{budget\_left} > \kappa_{\text{retrieve}} \;\land\; \text{new\_info\_expected} \Big].
$$

The policy selects the top claim by $P$, builds a query from the claim, retrieves, verifies, and updates $U$. It repeats until the stopping condition holds.

### 7.7 Stopping condition

Stop when **any** of these holds:

1. **Sufficiency:** all claims have $S(c_i) \ge \tau_S$ (or $U(c_i) \le \tau_U$).
2. **Budget:** $\text{spent} \ge B$ (retrieval calls, tokens, or time).
3. **Marginal benefit:** estimated reduction in expected risk from the next retrieval is below its cost:
   $\Delta \text{risk} / \Delta \kappa < \lambda$.
4. **No progress:** the last retrieval added no new evidence or did not reduce any claim's $U$ by more than $\epsilon$ (prevents loops).
5. **Iteration cap:** correction rounds reached $T_{\max}$.

### 7.8 Cost model

$\kappa = w_r \cdot n_{\text{retrieve}} + w_g \cdot n_{\text{tokens}} + w_l \cdot t_{\text{latency}}$, with weights set by the deployment. We report raw counts as well as weighted cost so others can re-weight.

### 7.9 Overall faithfulness

$$
F(a^*) = \frac{1}{m}\sum_{i=1}^m \mathbf{1}\big[S(c_i) \ge \tau_S \;\land\; K(c_i) \le \tau_K \;\land\; \text{citation aligns}\big].
$$

Report also unfaithful rate $= 1-F$, and separately factual error rate against ground truth.

---

## 8. Proposed architecture: UARS-RAG

Ten candidate modules. After each, we say whether it is **necessary** for a minimum viable experiment.

**Module 1 — Query processing.** Split the question into sub-questions; estimate complexity (needed for routing). *Status:* needed only for multi-hop; complexity classifier can be replaced by a fixed multi-hop path in the MVP.

**Module 2 — Initial retrieval.** Hybrid BM25 + dense, then a cross-encoder reranker; keep top-k. *Status:* necessary (standard, cheap).

**Module 3 — Initial answer generation.** Greedy generation with instructions to cite passage IDs per sentence. *Status:* necessary.

**Module 4 — Atomic claim decomposition.** LLM prompt to split into atomic factual claims with source span and cited IDs; mark non-factual. *Status:* necessary. Use FActScore-style decomposition.

**Module 5 — Hallucination/faithfulness detection.** For each (claim, passage) pair, an NLI model gives supported / refuted / neutral; a light verifier (NLI cross-encoder or a small LLM) handles cases where NLI is weak. Detect: unsupported, contradicted, missing evidence, citation mismatch. *Status:* necessary.

**Module 6 — Uncertainty estimation.** Compute the four signals and combine with a calibrated logistic model (Section 7.1). *Status:* necessary; can drop the model signal for the black-box variant (Gap 11).

**Module 7 — Adaptive retrieval controller.** Implements $P(c_i)$, query generation per claim, retrieval, and re-verification. *Status:* necessary — this is the core hypothesis.

**Module 8 — Selective correction engine.** For claims with $N(c_i)=1$, rewrite *only* that claim using the best evidence; splice back into the answer; keep citations. Handle conflicts by preferring the most recent/most authoritative source and flagging uncertainty. *Status:* necessary.

**Module 9 — Final verification.** Re-decompose or re-use claims; re-check all claims; check the corrected text has no new unsupported content. Accept the new draft only if its faithfulness score is $\ge$ the old one (**monotone acceptance**, Gap 4). *Status:* necessary.

**Module 10 — Cost-aware stopping controller.** Implements Section 7.7. *Status:* necessary — this is the second half of the hypothesis.

**What we drop for the MVP:** Module 1's complexity classifier (use fixed retrieval), the learned MLP combiner (use logistic regression), and graph/agentic retrieval. These add complexity without being needed to test the core claim.

---

## 9. Algorithm pseudocode

```
INPUT: question q, corpus D, budgets B=(retrieval, tokens, time),
       thresholds (tau_U, tau_S, tau_K, tau_P, T_max)
OUTPUT: answer a*, claim confidence map

# ---- Phase A: initial answer ----
subq = decompose_query(q)                       # Module 1
E0   = hybrid_retrieve(subq, D, k=10)            # Module 2: BM25 + dense + rerank
a    = generate_with_citations(q, E0)            # Module 3
C    = atomic_claims(a)                          # Module 4: list of (text, span, cited_ids)
for c in C:
    c.E = evidence_for(c, E0)                    # passages cited or semantically matched
    c.U = estimate_uncertainty(c, c.E)           # Module 6
    c.S = sufficiency(c, c.E)
    c.K = contradiction(c, c.E)

spent = initial_cost(E0, a)
tries = {c.id: 0 for c in C}
seen  = set(id(d) for d in E0)

# ---- Phase B: adaptive loop ----
while spent < B and rounds < T_max:
    # 7.4 priority
    for c in C:
        c.P = c.U * (1 - c.S) * (1 + alpha*c.K) / (1 + tries[c.id])
    c* = argmax_{c in C} c.P
    # 7.6 policy gate
    if c*.P <= tau_P: break
    if no_expected_new_info(c*, D, seen): break
    # module 7: claim-targeted query
    query = claim_to_query(c*, partial_evidence=c*.E)
    Enew  = hybrid_retrieve([query], D, k=5)
    Enew  = [d for d in Enew if id(d) not in seen]
    if not Enew: break                            # no-progress stop
    seen.update(id(d) for d in Enew)
    spent += cost(query, Enew)
    tries[c*.id] += 1

    # module 5+6: re-verify
    old_risk = c*.U
    c*.E = merge_top(c*.E, Enew)
    c*.S = sufficiency(c*, c*.E)
    c*.K = contradiction(c*, c*.E)
    c*.U = estimate_uncertainty(c*, c*.E)

    # module 8: selective correction for this claim only
    if needs_correction(c*):                      # 7.5
        c*.text_new, c*.cite_new = rewrite_claim(c*, c*.E)
        a_new = splice(a, c*, c*.text_new, c*.cite_new)
        spent += cost_edit(c*)
        # module 9: monotone acceptance
        C_new = atomic_claims(a_new)
        if faithfulness(C_new) >= faithfulness(C):
            a, C = a_new, C_new
        else:
            reject_edit(c*)

    # 7.7 marginal-benefit stop
    if (old_risk - c*.U) < epsilon and spent_delta >= lambda:
        break

# ---- Phase C: final check ----
C = atomic_claims(a)                              # Module 9
for c in C:
    c.U = estimate_uncertainty(c, c.E)
    c.conf = calibrate(1 - c.U)
answer_conf = aggregate_claim_confidence(C)       # e.g. min or noisy-OR
if answer_conf < tau_abstain and budget_exhausted():
    return abstain_or_hedge(a, answer_conf)
return a, {c.id: c.conf for c in C}
```

**Controller core (pseudocode, compact):**

```
select_claim(C): return argmax P(c)
can_retrieve(c, B, seen): return c.P > tau_P and budget_left > 0 and new_info_possible
stop(C, B, spent, last_delta):
    return (all c.U <= tau_U)
        or (spent >= B)
        or (last_delta < lambda)
        or (rounds >= T_max)
```

---

## 10. Dataset selection

| Dataset | Measures | Why suitable | Limitations | Use here |
|---|---|---|---|---|
| Natural Questions [Verified: 307k train, 7.8k dev, 7.8k test] | Open-domain QA on real queries | Real user questions | Short answers; easy retrieval saturates | Short-form QA baseline |
| TriviaQA [Verified: 95k QA, 650k evidence triples] | Reading comprehension / open QA | Large, complex questions | Distant supervision noise | Short-form QA |
| HotpotQA [Verified: 113k multi-hop] | Multi-hop QA with supporting facts | Tests whether claim-targeted retrieval finds missing hops | Distractor setting easier than fullwiki | Multi-hop retrieval test |
| MuSiQue [Verified secondary] | Hard multi-hop | Compositional reasoning | Small | Hard multi-hop |
| FEVER [Verified: 185,445 claims; SUPPORTED/REFUTED/NOTENOUGHINFO] | Fact verification | Direct labels for supported/refuted; has NOTENOUGHINFO | Claims are Wikipedia-derived, often single-hop | Claim verification / contradiction tests |
| ASQA + ALCE [Verified: ASQA is ambiguous factoid → long-form; ALCE adds citation metrics] | Long-form QA with citation quality | Measures citation precision/recall and correctness | Requires careful citation evaluation | Main long-form and citation test |
| QAMPARI / ELI5 (ALCE) [Verified] | List QA / long explanatory QA | Diverse long-form | Evaluation cost | Long-form robustness |
| TruthfulQA [Verified: 817 questions, 38 categories] | Resistance to misconceptions | Tests false beliefs | Small | Adversarial/misconception test |
| HaluEval [Verified: 35k samples] | Hallucination recognition | Direct hallucination labels | Synthetic perturbations | Detector evaluation |
| RAGTruth [Verified: ~18k responses, word-level] | Real RAG hallucinations | Human word-level labels | English, specific generators | Claim-level detector training/eval |
| FRANQ-style dual labels [Verified: 2026] | Factuality vs faithfulness | Separates the two | New; need access | Evaluation of Gap 5 |

**Main evaluation set (MVP):** HotpotQA (multi-hop), ASQA via ALCE (long-form + citation), FEVER (verification/contradiction), TruthfulQA (misconceptions), plus RAGTruth for detector AUROC. This gives factuality, faithfulness, citation, and hallucination detection in one harness.

---

## 11. Baselines

All baselines must be runnable with the same generator and retriever to be fair.

1. **Naive RAG** — dense top-k, answer, no check.
2. **Hybrid RAG** — BM25 + dense + cross-encoder rerank.
3. **Self-RAG** — use the released model if GPU allows; otherwise a prompted approximation is *not* a fair Self-RAG baseline and must be labeled as an approximation (or omit).
4. **Corrective RAG (CRAG)** — external evaluator, Correct/Incorrect/Ambiguous, refine or web/fallback (use corpus fallback instead of live web for reproducibility).
5. **Adaptive-RAG** — query-complexity classifier routing.
6. **Claim-verification baseline** — RAC-style atomic fact correction (retrieve per fact, edit), no uncertainty gating and no budget stopping.
7. **UARS-RAG** — proposed.

Report which baselines are reproduced vs re-implemented. If a baseline cannot be run fairly, say so and exclude it.

---

## 12. Evaluation metrics

**Factuality**
- Hallucination rate = fraction of claims not supported by evidence (unfaithful rate).
- Claim-level factual precision = supported claims / total claims (FActScore style).
- Faithfulness = fraction of claims entailed by retrieved context (NLI judgment, human-checked on a sample).
- Unsupported claim rate = claims with no supporting passage.
- Citation correctness = ALCE citation precision and recall.

**Retrieval**
- Recall@K, Precision@K, MRR, nDCG@10 against supporting passages (HotpotQA/FEVER labels).
- Evidence coverage = fraction of claims with at least one supporting passage found.

**Efficiency**
- Average retrieval calls per question, correction rounds, input/output tokens, latency, cost per query.
- **Cost per correctly answered question** = total cost / number of faithful answers. This is the key comparison metric.

**Uncertainty**
- AUROC and AUPRC for claim-level hallucination detection.
- ECE and Brier score for calibrated claim confidence.
- Risk–coverage curve (selective risk at fixed coverage) and AURC.

**Definitions:** ECE $= \sum_b \frac{|B_b|}{n} |\text{acc}(B_b) - \text{conf}(B_b)|$ (bins by confidence); Brier $= \frac{1}{n}\sum (p_i - y_i)^2$; AUROC = probability a random unsupported claim scores higher uncertainty than a random supported claim.

---

## 13. Experimental design and ablations

**Main experiment:** 7 systems × 4–5 datasets × ≥2 generators (e.g., one open 7–8B model and one larger or API model) × 3 seeds where sampling is used. Paired comparisons per question (McNemar for binary, bootstrap for continuous). Report 95% CIs and effect sizes (Cohen's h / paired bootstrap difference). Control for multiple comparisons (Holm–Bonferroni) across the ablation grid.

**Ablations (leave-one-out):**
- − uncertainty estimation (use only NLI support)
- − claim decomposition (answer-level verification)
- − evidence verification (correct from any retrieved passage)
- − adaptive retrieval (always retrieve top-k for every claim)
- − selective correction (regenerate whole answer)
- − cost-aware stopping (fixed max iterations)
- ± thresholds $\tau_U, \tau_S, \tau_K, \tau_P$
- ± retrieval budget $B \in \{1,2,4,8\}$
- ± correction iterations $T_{\max} \in \{0,1,2,3\}$
- retrieval method (BM25 / dense / hybrid), embedding model, reranker, generator
- black-box vs white-box uncertainty variant

**Noise control:** fix seeds for sampling; use identical retriever index and prompt templates across systems; log every LLM call; cache responses; run each config 3 times and report the mean and spread. Distinguish real gains from noise by reporting paired CIs and by requiring the lower CI bound of the gain to be above zero.

**Error analysis:** sample 100 corrected answers and label failures by the taxonomy in Section 16. Report inter-annotator agreement on a subset.

---

## 14. Statistical analysis

- Paired bootstrap (10,000 resamples) for metric differences and CIs.
- McNemar test for per-question correctness changes.
- Wilcoxon signed-rank for non-normal paired cost differences.
- Holm–Bonferroni correction for the ablation family.
- Report effect sizes, not just p-values.
- Pre-register the primary metric (cost per correctly answered question and unfaithful-claim rate) to avoid cherry-picking.
- For calibration, report reliability diagrams and ECE with confidence intervals.

---

## 15. Implementation plan

**Recommended minimal stack (reproducible):**
- Python 3.11, PyTorch, Hugging Face `transformers`.
- Retrieval: `rank_bm25` (or Pyserini) + `sentence-transformers` dense (e.g., a BGE/E5 model) + FAISS or Qdrant for the index.
- Reranker: a small cross-encoder.
- NLI verifier: a DeBERTa-MNLI class model.
- Generator: one open instruction model (7–8B, quantized) for a fully local run; one API model for the black-box variant.
- Evaluation: reuse ALCE scripts, FActScore-style atomic facts, RAGTruth labels; use `scipy`/`statsmodels`; MLflow or a simple CSV/JSONL logger for runs.
- Avoid heavy frameworks (LangChain/LlamaIndex) for the core loop; they hide prompts and hurt reproducibility. Use plain Python classes.

**Folder structure (suggested):**
```
uars-rag/
  configs/            # budgets, thresholds, model ids
  data/               # raw + processed datasets (gitignored)
  index/              # FAISS/Qdrant indexes
  src/
    retrieve.py       # BM25, dense, hybrid, rerank
    generate.py       # generator wrapper + citation prompt
    claims.py         # atomic decomposition
    verify.py         # NLI + light verifier
    uncertainty.py    # 4 signals + calibrated combiner
    controller.py     # priority, stopping, query gen
    correct.py        # selective edit + splice
    pipeline.py       # end-to-end loop
  eval/
    metrics.py        # factuality, retrieval, cost, calibration
    run_ablation.py
  logs/               # JSONL of every call + decision
  results/
  tests/
```

**Reproducibility controls:** pin model revisions and seeds, log prompts and outputs, cache LLM calls, record hardware and versions, publish the exact config for each table.

---

## 16. Computational feasibility (estimates, not measurements)

We did not run these systems here. The following are **[Estimate]**.

| Config | VRAM | RAM | Notes |
|---|---|---|---|
| CPU-only, 7B quantized | — | 16–32 GB | Very slow (seconds–minutes per answer); ok only for tiny samples |
| Consumer GPU (16–24 GB), 7–8B 4-bit | 8–16 GB | 16–32 GB | Workable for a 7B generator + NLI + reranker; batch eval over 500–1000 questions feasible in hours–days |
| Cloud GPU (A100 40/80 GB) | 40–80 GB | 64 GB+ | Comfortable; can run Self-RAG 7B/13B |
| API LLM | — | — | No local VRAM; cost per token; best for black-box variant |

Rough per-question cost: initial retrieval (~10 passages) + 1 generation + claim decomposition (1 call) + NLI on claims (cheap) + up to $B$ claim retrievals + up to $T$ edits. For a 7B local model this is a few seconds to ~30 s per question; for an API model, a few cents per question at current prices. A 1,000-question run with ~3 LLM calls average is thousands of calls in total — budget accordingly.

**How to reduce cost without losing validity:**
- Use cached retrieval and cached generations for shared baselines.
- Evaluate on stratified samples (300–500 per dataset) with CIs, then confirm main results on full dev sets.
- Use a small NLI model for the verifier; reserve the LLM verifier for uncertain cases only.
- Run ablations on one dataset first, then the full grid only for the final configuration.
- Use black-box sampling only where the claim-level signal needs it; otherwise use NLI.

---

## 17. Failure taxonomy and mitigations

| # | Failure | Cause | Detect | Mitigate |
|---|---|---|---|---|
| F1 | No relevant document exists | Corpus gap | Low $S$, low retrieval score | Abstain/hedge; do not fabricate; report "insufficient evidence" |
| F2 | Sources contradict | Conflicting evidence | High $K$ | Retrieve a resolving source; prefer recent/authoritative; flag or hedge |
| F3 | Outdated source | Stale corpus | Conflict with newer date | Date-aware ranking; flag recency |
| F4 | Misleading but similar passage | Dense retrieval false positive | High relevance, low NLI support | Require NLI support, not just similarity; rerank |
| F5 | Unsupported claim despite good evidence | Generator ignores evidence | Low $S$, low $U_{\text{evidence}}$ mismatch | Per-claim verification + edit |
| F6 | Verifier accepts hallucination | NLI false positive | Spot-check; low calibration | Stronger verifier for uncertain claims; human-audit sample |
| F7 | Verifier rejects correct claim | NLI false negative | High false-rejection rate | Monotone acceptance; second verifier; abstain instead of delete |
| F8 | Repeated incorrect info in many sources | Source echo | Multiple near-identical passages | Source diversity/dedup; do not treat duplicates as independent support |
| F9 | Repeated retrieval of same evidence | No novelty check | `seen` set | Novelty penalty; stop on no-progress |
| F10 | Extra retrieval raises latency, not factuality | Diminishing returns | Marginal $\Delta U$ small | Marginal-benefit stop |
| F11 | Over-cautious refusal | Thresholds too high | Low coverage | Tune $\tau$ on risk–coverage; report coverage |
| F12 | Edit introduces new hallucination | Rewrite error | Re-verify new claims | Monotone acceptance; reject worse draft |

---

## 18. Novelty assessment and three research variants

**What is already known:** adaptive retrieval triggered by uncertainty (FLARE, DRAGIN, SeaKR, QuCo-RAG); claim-level post-correction (RAC, ARE, RARR); claim-level uncertainty-guided verification (VICTOR, FRANQ, SURE-RAG, FACTOR). The individual pieces are largely covered.

**What is genuinely different in UARS-RAG (hypothesis):** the *joint* calibrated risk score, the *cost-aware marginal-benefit stopping rule*, and *monotone selective correction*, evaluated by cost-per-faithful-answer and calibration. This is a systems/empirical contribution, not a new primitive. We must test it against the closest baselines (RAC, VICTOR-style, SURE-RAG-style) and report honestly.

### Variant A — Minimum viable contribution
- **Hypothesis:** claim-level selective correction with a simple calibrated uncertainty gate reduces unfaithful claims at lower cost than answer-level CRAG and RAC.
- **Difficulty:** low–medium. **Experiments:** HotpotQA + ASQA + FEVER, 2 generators, 3 seeds. **Compute:** consumer GPU/API, modest.
- **Risk:** VICTOR/RAC already show much of this; gain may be small.

### Variant B — Strong contribution
- **Hypothesis:** adding the marginal-benefit stopping rule and monotone acceptance gives a better factuality–cost frontier than fixed-budget claim correction, and calibration (ECE/Brier) is competitive.
- **Difficulty:** medium. **Experiments:** full ablation grid, risk–coverage curves, cost frontier, black-box vs white-box, failure analysis. **Compute:** cloud GPU or API; 3–5k queries.
- **Risk:** stopping rule may not beat simple "retrieve k per claim"; effect may be dataset-dependent.

### Variant C — Ambitious contribution
- **Hypothesis:** uncertainty-guided evidence acquisition with expected-information-gain decisions (Bayesian/decision-theoretic) outperforms myopic heuristics and transfers across corpora, including conflict and outdated-source settings.
- **Difficulty:** high. **Experiments:** add a conflict/outdated test set, multi-hop composition, theory (bound on risk reduction), large model sweep. **Compute:** substantial.
- **Risk:** EIG is expensive to estimate; gains may not justify complexity.

---

## 19. Independent review passes

### Review 1 — Skeptical NLP reviewer
- The core pieces exist (VICTOR, SURE-RAG, RAC, FRANQ). Novelty is thin unless the joint controller shows a clear factuality-per-cost win.
- The uncertainty combiner is a logistic regression on correlated signals; the "calibration" claim needs cross-fitted ECE on held-out data, not in-sample.
- Claim decomposition by LLM is noisy; errors propagate. Need decomposition quality analysis (precision/recall against human atoms).
- NLI verifiers have domain shift and false accept/reject. Monotone acceptance helps but can freeze a bad first draft.
- You must compare against the *strongest* closest baseline, not just Self-RAG/CRAG. A reviewer will ask for VICTOR/RAC/SURE-RAG comparisons.
- Risk–coverage and cost metrics must be pre-registered.

### Review 2 — Systems engineer
- The loop can still make many LLM calls (decomposition + per-claim query + edit + re-verify). Track real token counts.
- Caching and batching are essential; an uncached 5k-query grid is expensive.
- Avoid LangChain; plain Python is simpler and more reproducible.
- Drop the complexity classifier for MVP; drop the graph/agentic module.
- Duplicate-retrieval and no-progress checks are cheap and necessary.
- Need a hard iteration cap and timeout in production.

### Review 3 — Conference reviewer (ACL/EMNLP/NeurIPS style)
- **Major weaknesses:** limited novelty versus 2025–2026 claim-level uncertainty work; no theory; risk that baselines are not reproduced faithfully; LLM-based evaluation circularity.
- **Minor weaknesses:** name is provisional; unclear how many annotations are human vs LLM; cost numbers must be measured, not estimated.
- **Missing experiments:** strong close-baseline comparisons; human evaluation on a sample; calibration with held-out cross-fitting; conflict subset; decomposition-error analysis.
- **Likely rejection reasons:** "incremental combination," "gains within noise," "evaluation uses LLM judge only."
- **Required improvements:** narrower contribution, pre-registered primary metric, human-verified claim labels on a sample, honest negative results.
- **Readiness:** not ready to submit as-is. After Variant B experiments with strong baselines and human spot-checks, it could be a solid Findings/short-paper contribution; a main-conference paper needs a clear effect and a theory or a strong new benchmark.

---

## 20. Revised proposal (after reviews)

**Revised claim:** UARS-RAG is a *cost-aware claim-level verification and correction controller* for black-box RAG. We test whether a calibrated multi-signal claim risk plus a marginal-benefit stopping rule and monotone acceptance improves **cost per faithful answer** over strong claim-level baselines (RAC, VICTOR-style, SURE-RAG-style) at matched factuality.

**Changes from the first draft:**
1. Drop Modules 1 (complexity classifier) and any graph/agentic retrieval from the MVP.
2. Make the closest baselines (RAC and a VICTOR/SURE-RAG-style claim verifier) the primary comparisons, not Self-RAG/CRAG.
3. Pre-register two primary metrics: unfaithful-claim rate and cost per faithful answer.
4. Add a human-verified claim-label sample of 100–200 answers to validate the automatic metrics.
5. Use cross-fitted calibration and report ECE/Brier with CIs.
6. Add a conflict/outdated-source subset and a no-answer subset (F1, F2, F3).
7. Report decomposition quality and ablation of each component, including "no stopping rule" and "no monotone acceptance."
8. State clearly that if the gain is within noise, the honest finding is that simpler claim-level correction is sufficient.

**Minimal next steps (ordered):**
1. Build the harness and reproduce Naive/Hybrid/RAC on HotpotQA and ASQA (300-question stratified samples, 2 seeds).
2. Add the uncertainty gate and controller; verify AUROC/ECE on RAGTruth and the sample.
3. Run the ablation grid on one dataset, then the full set.
4. Add human spot-check of 150 answers; compute inter-annotator agreement.
5. Write up with pre-registered metrics, CIs, and a cost frontier.

---

## 21. Verified bibliography

All entries below were checked during this research. Venues and links as found.

1. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. https://papers.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf
2. Asai, Wu, Wang, Sil, Hajishirzi (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* ICLR 2024. arXiv:2310.11511. https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html
3. Yan, Gu, Zhu, Ling (2024). *Corrective Retrieval Augmented Generation.* arXiv:2401.15884. https://arxiv.org/abs/2401.15884
4. Jeong, Baek, Cho, Hwang, Park (2024). *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity.* NAACL 2024. arXiv:2403.14403. https://aclanthology.org/2024.naacl-long.389/
5. Jiang et al. (2023). *Active Retrieval Augmented Generation (FLARE).* EMNLP 2023. https://aclanthology.org/2023.emnlp-main.495/
6. Su, Tang, Ai, Wu, Liu (2024). *DRAGIN: Dynamic Retrieval Augmented Generation based on the Real-time Information Needs of Large Language Models.* ACL 2024. arXiv:2403.10081. https://aclanthology.org/2024.acl-long.702/
7. Yao et al. (2025). *SeaKR: Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation.* ACL 2025. arXiv:2406.19215. https://aclanthology.org/2025.acl-long.1312/
8. Gao, Dai, Pasupat, Chen, et al. (2023). *RARR: Researching and Revising What Language Models Say, Using Language Models.* ACL 2023. arXiv:2210.08726. https://aclanthology.org/2023.acl-long.910/
9. Dhuliawala, Komeili, Xu, Raileanu, Li, Celikyilmaz, Weston (2024). *Chain-of-Verification Reduces Hallucination in Large Language Models.* Findings of ACL 2024, 3563–3578. DOI 10.18653/v1/2024.findings-acl.212. https://aclanthology.org/2024.findings-acl.212/
10. Gao, Yen, Yu, Chen (2023). *Enabling Large Language Models to Generate Text with Citations (ALCE).* EMNLP 2023. https://aclanthology.org/2023.emnlp-main.398/
11. Min et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP 2023. https://aclanthology.org/2023.emnlp-main.741/
12. Niu et al. (2024). *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.* ACL 2024. https://aclanthology.org/2024.acl-long.585/
13. Li et al. (2023). *HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models.* EMNLP 2023. https://aclanthology.org/2023.emnlp-main.397/
14. Lin, Hilton, Evans (2022). *TruthfulQA: Measuring How Models Mimic Human Falsehoods.* ACL 2022. https://aclanthology.org/2022.acl-long.229/
15. Farquhar, Kossen, Kuhn, Gal (2024). *Detecting hallucinations in large language models using semantic entropy.* Nature 620. https://www.nature.com/articles/s41586-024-07421-0
16. Ru et al. (2024). *RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation.* NeurIPS 2024 (Datasets & Benchmarks). https://proceedings.neurips.cc/paper_files/paper/2024/file/27245589131d17368cccdfa990cbf16e-Paper-Datasets_and_Benchmarks_Track.pdf
17. Yang et al. (2024). *CRAG — Comprehensive RAG Benchmark.* NeurIPS 2024 (Datasets & Benchmarks). arXiv:2406.04744. https://proceedings.neurips.cc/paper_files/paper/2024/file/1435d2d0fca85a84d83ddcb754f58c29-Paper-Datasets_and_Benchmarks_Track.pdf
18. Thorne et al. (2018). *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL 2018. https://aclanthology.org/N18-1074/
19. Yang et al. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* EMNLP 2018. https://aclanthology.org/D18-1259/
20. Kwiatkowski et al. (2019). *Natural Questions.* TACL 2019. https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00276/43518/
21. Joshi et al. (2017). *TriviaQA.* ACL 2017. https://aclanthology.org/P17-1147/
22. Stelmakh et al. (2022). *ASQA: Factoid Questions Meet Long-Form Answers.* EMNLP 2022. https://aclanthology.org/2022.emnlp-main.566/
23. Trivedi, Balasubramanian, Khot, Sabharwal (2023). *IRCoT: Interleaving Retrieval with Chain-of-Thought Reasoning.* ACL 2023. https://aclanthology.org/2023.acl-long.557/
24. Gou et al. (2024). *CRITIC: LLMs Can Self-Correct with Tool-Interactive Critiquing.* ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/file/fef126561bbf9d4467dbb8d27334b8fe-Paper-Conference.pdf
25. Li, Flanigan (2025). *RAC: Efficient LLM Factuality Correction with Retrieval Augmentation.* Findings of EMNLP 2025, 25145–25159. https://aclanthology.org/2025.findings-emnlp.1370/
26. Fadeeva et al. (2026). *Faithfulness-Aware Uncertainty Quantification for Fact-Checking the Output of Retrieval-Augmented Generation (FRANQ).* Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.338/
27. Stephen, Vignesh (2026). *Uncertainty-guided claim-level verification with adaptive retrieval for hallucination mitigation in LLMs (VICTOR).* Computers and Electrical Engineering. DOI 10.1016/j.compeleceng.2026.111514.
28. Qiu, Han, Huang (2026). *SURE-RAG: Sufficiency and Uncertainty-Aware Evidence Verification for Selective Retrieval-Augmented Generation.* arXiv:2605.03534. https://arxiv.org/html/2605.03534
29. El-Yaniv, Wiener (2010). *On the Foundations of Noise-free Selective Classification.* JMLR 11:1605–1641. https://jmlr.org/papers/v11/el-yaniv10a.html
30. Geifman, El-Yaniv (2019). *SelectiveNet.* ICML 2019. https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf
31. Xiong et al. (2024). *A Survey of Confidence Estimation and Calibration in Large Language Models.* NAACL 2024. https://aclanthology.org/2024.naacl-long.366/
32. Yan et al. (2025). *Atomic Fact Decomposition Helps Attributed Question Answering (ARE).* IEEE 2025. https://ieeexplore.ieee.org/document/11159096
33. *GaRAGe: A Benchmark with Grounding Annotations for RAG Evaluation.* Findings of ACL 2025. https://aclanthology.org/2025.findings-acl.875/
34. *QuCo-RAG: Quantifying Uncertainty from the Pre-training Corpus for Dynamic Retrieval-Augmented Generation.* Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.812/
35. *UA-RAG: Uncertainty-aware dynamic retrieval-augmented generation.* Neurocomputing (ScienceDirect), 2026. https://www.sciencedirect.com/science/article/abs/pii/S0925231226017558
36. *Let It Try First: Uncertainty-Guided Retrieval Switching for Retrieval-Augmented QA (TF-RAG).* ACM Web Conference 2026. https://dl.acm.org/doi/10.1145/3774904.3792870
37. *D²-RAG: Dual-Decision Retrieval-Augmented Generation.* Findings of ACL 2026. http://aclanthology.org/2026.findings-acl.754
38. *CONFRAG: Confidence-Guided Retrieval-Augmented Generation.* EMNLP 2026 Industry. https://aclanthology.org/2026.emnlp-industry.171.pdf
39. *Auto-RAG: Autonomous Retrieval-Augmented Generation for Large Language Models.* arXiv:2411.19443. https://arxiv.org/html/2411.19443
40. *RECHINKING / Rethinking Evaluation for LLM Hallucination Detection (TRIVIA+).* ACL 2026. https://aclanthology.org/2026.acl-long.680.pdf
41. *FACTOR: Not All Claims Are Equally Risky.* arXiv:2606.22474. https://arxiv.org/html/2606.22474
42. *Entropic Claim Resolution: Uncertainty-Driven Evidence Selection for RAG.* arXiv:2603.28444. https://arxiv.org/html/2603.28444

**Unverified / caution:** Some 2026 entries (e.g., VICTOR, SURE-RAG, FACTOR, ECR, QuCo-RAG) are recent and were seen mainly through abstracts and venue listings; their exact reported numbers were not independently checked. Treat their results as reported claims, not re-verified facts. Several DOIs and URLs above use the publisher page rather than a PDF; check access.

---

## 22. Deliverable checklist

| # | Deliverable | Where |
|---|---|---|
| 1 | Executive summary | §1 |
| 2 | Literature review | §2 |
| 3 | Verified bibliography | §21 |
| 4 | Comparison matrix | §3 |
| 5 | Gap analysis | §4 |
| 6 | Novelty assessment | §18 |
| 7 | Problem definition | §6 |
| 8 | Mathematical framework | §7 |
| 9 | Architecture | §8 |
| 10 | Pseudocode | §9 |
| 11 | Dataset justification | §10 |
| 12 | Baseline plan | §11 |
| 13 | Experimental methodology | §13 |
| 14 | Metric definitions | §12 |
| 15 | Ablation design | §13 |
| 16 | Statistical analysis | §14 |
| 17 | Compute feasibility | §16 |
| 18 | Failure/risk analysis | §17 |
| 19 | Implementation roadmap | §15, §20 |
| 20 | Publication-ready proposal | §18–§20 |

---

*End of research document.*
