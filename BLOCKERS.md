# Blockers and limitations

## 2026-12-06 post-pilot empirical limits

- `eacr-pilot-dev-10-v2` completed 10/10, but all 28 EACR content-edit decisions abstained. Faithfulness and UCR match unchanged RAG; correction accuracy, safe-removal precision and answer-completeness behavior under actual edits remain unmeasured. This is a research limitation, not an execution failure.
- FEVER public-label development/test verification and an isotonic support map are complete. The map is not a safe-removal calibration, and the pilot manifest records no calibration input. RAGTruth span evaluation, local-Qwen verdict validation and the untouched final cohort remain pending. Do not treat FEVER test or this ASQA pilot as threshold-tuning data.
- The previous `eacr-pilot-dev-10` stays partial (9/10) by design; do not overwrite it or bypass its source-hash integrity. The corrected run uses `eacr-pilot-dev-10-v2`.

## 2026-12-06 EACR empirical limits

- Four manual-only EACR variants are implemented with conservative synthetic-tested gates. No FEVER calibration, RAGTruth detection evaluation or ASQA EACR pilot was run automatically; their actual accuracy and removal/correction safety are unknown. FEVER SUPPORTS/REFUTES labels and RAGTruth spans cannot be relabeled as human judgments of safe ASQA sentence removal. The local Qwen quote-grounded verdict has structural checks but no measured accuracy on public labels.
- Minimal factual correction currently supports only a single numeric token in a functional relation corroborated by two sources and repair NLI. Entity, negation, multiple-value and multi-claim rewriting abstains. Targeted recovery reranks only the shared permitted evidence pool to preserve paired-comparison fairness; broader retrieval would require a separately versioned protocol.
- The 50-question ASQA final cohort remains untouched. Its published performance cannot be inferred from synthetic tests or prior v7 results. The researcher must manually run disjoint public development validation before using final evaluation claims.

## Current EACR validation blockers (2026-12-05)

- The exact model-internal reason for 0.018302 entailment on the Resident Evil 7 supporting span is unproven. Stored outputs contain probabilities and spans, not raw logits; rerunning that benchmark question is not authorized. Synthetic CUDA controls show correct label ordering and pair direction. Treat low entailment as uncertainty, not hallucination.
- FEVER paper-dev/paper-test evidence pages overlap by 67 IDs; the new manual protocol filters test pairs with development pages. The official archive lacks 32 referenced pages, recorded in `data/public/fever/gold_pages_manifest.json`. FEVER NOT ENOUGH INFO lacks gold premises.
- RAGTruth `implicit_true` spans and answer/context boundaries cannot certify safe sentence deletion. Public verification labels are not project-specific safe-edit labels. EACR edit gates are implemented and manual-only, but their empirical accuracy remains unvalidated. No artificial `human_adjudicated` flag is used.
- The proposal PDF was rendered and visually checked. DOCX rendering remains blocked by missing `pdf2image`/LibreOffice in the available Windows renderer; native footnotes and same-source PDF build passed structural checks.

- `benchmark-v6-50` remains permanently partial at 46/50 under its original source/config hashes. The user manually completed successor `benchmark-v7-50` at 50/50. Its results predate this critic-gate correction and remain historical.
- Experimental critic removal has no disjoint human-adjudicated development calibration. The flag-only development run, two-reviewer adjudication and manual held-out evaluation remain required. Zero observed development false removals would not establish population safety.
- Multi-source evidence selection is conservative and confined to the five-document retrieved pool. If complete relevant evidence cannot fit 512 tokens, verification defers; no silent CPU/off-device fallback or evidence truncation is authorized.

- Pilot-v5 has 26 claims with 5 repair-supported/evaluator-rejected, 2 repair-rejected/evaluator-supported and 1 repair-conflicting/evaluator-supported disagreements. Virginia's explicit 34-state-park evidence is in selected spans, but both NLI models reject the full claim wording. Stored probabilities cannot isolate the cause; human labels are needed. Do not use low entailment alone to remove those claims.
- The conservative critic found zero automatic removal candidates in a read-only pass over pilot-v5. A manually initiated paired run may leave SCCR and SCCR + Critic Removal tied; do not relax thresholds post hoc or claim removal effectiveness. The operational `confirmed_lack_of_support` gate is not ground truth and still requires human adjudication.

- The completed user-run `pilot-v4-10` is historical and contains a confirmed citation-boundary error. Its pooled primary metrics are preserved but method improvements require a fresh, manually initiated `pilot-v5-10` to reassess. All ten answer logs passed read-only reuse verification; source-hash integrity forbids resuming the old run under corrected code.
- The stronger lexical omission guard flags seven of 26 stored pilot-v4 parent claims and conservatively falls back to each original sentence. It cannot establish semantic completeness or validate legitimate paraphrases without human annotation.

- `pilot-v3-10` remains partial at 9/10; its source/config identity cannot be bypassed for resume. New extraction behavior and full-run metrics await the user's manual `pilot-v4-10`. The existing nine question outputs are preserved and usable only for explicitly labeled partial inspection; answer logs can be reused with strict matching. See [atomic audit](docs/setup/ATOMIC_EXTRACTION_RELIABILITY_REPORT.md).

- The installed Qwen3-4B/Ollama template emits reasoning despite `think=false` and `/no_think`; this consumed the historical 768-token output cap. Fixed larger budgets and one retry are implemented, but a fresh pilot must be manually run to establish actual success and speed. See [generation report](docs/setup/GENERATION_RELIABILITY_REPORT.md).
- `pilot-v2-10` is historically partial (3 completed, fourth failed, six unattempted). The updated code/config cannot pass its original resume-integrity hash; use a new experiment ID. Do not present it as a complete benchmark.

- Official ALCE AutoAIS citation scoring uses a large T5 XXL verifier whose full placement on the 6 GB RTX 4050 has not been established. The adapter supports ALCE-format export and the original evaluator's lightweight STR-EM/length path; the pinned source checkout and its two missing import dependencies were installed and verified on a synthetic fixture. No CPU offload or proxy equivalence is authorized. Actual benchmark-level official scores await a manually completed benchmark.
- Human agreement, calibration, risk-coverage and research results require independent held-out reviewer labels and manually initiated benchmarks. The code paths are available but no labels or research metrics have been fabricated.

- The one-question smoke completed on the reserved ASQA ID. Earlier malformed extraction attempts remain in logs. The historical independent NLI classified both claims unsupported because of evidence-context mismatch; versioned title-aware replay classifies both supported. Neither one-question result establishes repair quality.
- The latest smoke found one atomic-extraction omission (year 1958). A recorded sentence fallback preserved it, but extraction quality still needs manual review and stronger semantic validation.
- The proposal PDF was generated independently from the same content source and its six pages inspected. Word COM rendering of the DOCX stalled; DOCX page layout is still unverified.
- Calibrated SCCR thresholds require manually collected held-out labels. No calibration or automatic tuning is authorized.
- Full-scale retrieval/evaluation and actual official benchmark scores have not been run under the automatic execution boundary; current independent NLI metrics are proxies. Combined-premise multi-source verification is implemented but was not exercised by the one-question smoke. RAGTruth case-score formulas can be applied manually to stored predictions; word-overlap remains a project proxy because prediction spans are sentence-level.
- Several published baselines are implemented as explicitly named local approximations, not exact reproductions. The current one-question smoke cannot validate effectiveness, calibration, rare error cases, or generalization.
- The dashboard has a guarded manual one-question demo over a selected ALCE evidence pool. Its startup and enabled form rendered without errors in Streamlit's test harness, without clicking the inference button. The actual demo inference path remains untested; the CLI is the authoritative smoke-budget and manual-research runner.
- Final-report DOCX was created but not visually paginated. The available renderer lacked pdf2image, LibreOffice is absent, and earlier Word COM rendering stalled. Its independently generated one-page PDF was visually inspected.
- Human-adjudicated support labels and a manually initiated pilot are still needed to validate the corrected evaluator beyond one smoke question. MiniCheck is only a documented candidate; it has not been selected, downloaded or verified for full CUDA placement. The local NLI proxy does not score irreducibly joint evidence for a single atom as a proven entailment.
- The regenerated proposal DOCX has valid native footnotes but could not be paginated without a working Word/LibreOffice renderer. Its same-source six-page PDF was rendered and visually inspected.
## 2026-12-06 controlled development limitations

- The fixed two-document pool did not satisfy conservative EACR's two-source edit gate; all 161 conservative edit decisions abstained. The separately named single-source arm restored 20 machine-corrupted originals but made no removals, so safe deletion is unmeasured.
- Independent MiniLM FEVER test accuracy was 82.36% on authentic gold-sentence pairs. Focused-span replay fixes direct-support misses for Minnehaha and Túpac but produces a Friday Night Lights contextual false positive. Automated natural-answer faithfulness remains imperfect.
- RAGTruth 40-case train-only validation is development evidence, not an untouched test. Public `implicit_true` spans cannot establish safe claim removal. No human-adjudicated natural-answer edit labels were fabricated.
