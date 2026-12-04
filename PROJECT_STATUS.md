# CiteRepair-RAG project status

Updated 2026-12-05. The complete original master prompt is preserved in `docs/research/MASTER_RESEARCH_SPECIFICATION.md` (starting at `MASTER RESEARCH AND DEVELOPMENT PROMPT`); subsequent user amendments override conflicts. This project is a separate local Git repository. Parent workspace GPU files are preserved.

## Completed phases

- Environment: RTX 4050 CUDA UUID, VRAM, RAM, dedicated Ollama server and full Qwen3-4B Q4 GPU placement verified. Existing `uv`, Git, Ollama and CUDA PyTorch reused.
- Data and models: ASQA, ELI5 and RAGTruth downloaded and validated; four pinned Hugging Face models cached. Mistral-7B Q4 is downloaded but cross-model inference has not been run.
- Implementation: hybrid retrieval within ALCE supplied candidate pools; Qwen answer generation; atomic-claim annotation with numeric-detail guard; citation parser and text-preserving renderer; SCR, NCR, CECR, MEGCR, SCCR; independent NLI proxy evaluator; caching, atomic checkpoints, resume, guarded manual runners and read-only dashboard. The latest synthetic unit/integration suite passed 48 tests. CECR has configurable weighted contrastive scoring and extended factual cues. Proposed multi-source MEGCR/SCCR repairs receive an explicit combined-evidence NLI check; oversized NLI inputs fail rather than truncate.
- Research materials: methodology/literature review, architecture figures, DOCX proposal, six-page PDF generated from the same proposal source, and IEEE LaTeX draft. PDF pages were rendered and inspected; DOCX structure was checked but a Word page render remains pending.

## Verification state

- 2026-12-05 continuation phase 1: Added factual cue assessment for dates, quantities, entities, relations, qualifiers and negation, explicit conflict warnings, best evidence-span offsets, and graph risk minimization. The new cues are conservative heuristics, not verified truth labels. 33 synthetic tests pass. The last live ASQA smoke remains the previously recorded single reserved question; no new ASQA IDs were used in this phase.

- Automatic smoke ledger `results/smoke-budget.json` contains one ASQA question ID (`-7013890438520559398`). A one-question run completed in `results/smoke-20261205`, covering five methods, citation parsing, generation, atomic extraction, NLI-based independent evaluation, storage and telemetry. Resume verified the completed checkpoint without recomputation. Ollama reported 2,675,410,206/2,675,410,206 bytes on GPU. No extraction fallback was used. The independent evaluator classified both claims unsupported, so repair effectiveness is not established by this smoke.
- A same-ID revalidation after metric changes completed in `results/smoke-metric-audit` (30.20 s, warmed caches), with all five outputs, no extraction fallback, full Ollama GPU placement and verified resume. This is still one distinct ASQA smoke question total.
- A further same-ID `results/smoke-atom-guard` run completed (51.32 s) after detecting that one LLM atom dropped the year 1958. The guard recorded one fallback to the original sentence, retaining that numeric detail. All five methods ran, full GPU placement was reported, and resume skipped the stored result. The LLM decomposition itself is therefore not fully reliable; the fallback is explicitly logged.
- The current CECR/combined-evidence code passed `results/smoke-joint-check` on the same reserved ID (15.41 s, warmed caches). All five methods completed. This example required no multi-source decision, so that branch is covered only by synthetic tests.
- No pilot, full, ablation, cross-model or tuning run has been executed. No full research result or optimal GPU configuration is established.
- Metric audit added explicit invalid citation, repair precision/coverage, laundering, incorrect attribution, redundancy/multi-evidence proxy, retention/deletion, response-level proxy and answer-length/claim-count fields with undefined official/gold fields. Combined-premise graph checks are implemented but have not yet been exercised on a multi-source smoke claim. Calibrated SCCR, official ALCE comparability and the remaining full master prompt metric/ablation set are incomplete or unverified.

## Next sequential phases

1. Continue methodology/metric coverage against the complete master prompt, including entity/temporal/qualifier/causal mismatch, evidence spans, full ablation set and official evaluation. Keep proxy and official metrics distinct.
2. Render/inspect DOCX pages; update documentation and handoff files.

The automatic research boundary remains at ten distinct ASQA questions in total. All larger experiments require the explicit manual commands in `docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md`.
# 2026-12-05 continuation: selective repair and evaluation interfaces

Extended factual verification with evidence spans and functional-year perturbations; CECR now uses validated contrastive margins, and MEGCR minimizes citation count plus configured risk. SCCR-Lite/Full, explicit actions, calibrated abstention and all master-listed ablation switches are implemented. Blinded CSV/XLSX annotation export and paired agreement are available for completed manual benchmarks. The ALCE export adapter and guarded official length/STR-EM invocation are implemented; official citation AutoAIS is not run or claimed. The latest authorized synthetic suite passed 44 tests. No new ASQA question or pilot/full experiment was run in this phase.

Additional baseline phase: keyword, keyword-plus-semantic-inspired, and ALCE TF-IDF-inspired selectors now share identical drafts/evidence within a run. Vanilla sparse versus hybrid retrieval is a separate run configuration. Manual human-labeled risk-coverage reporting is available. Latest unit/integration suite: 45 passed. These are interfaces and tests, not measured research effectiveness.

Same-ID smoke validation: `smoke-selective-audit` completed but optional Hugging Face metadata lookups caused long retries. The inference adapter now forces offline loading of pinned local Hugging Face revisions. `smoke-offline-validation` completed in 20.15 seconds, verified full Ollama GPU placement, and immediate resume skipped the completed question. The smoke ledger still contains one distinct ASQA ID. One atomic-extraction fallback remains logged. See `docs/setup/GPU_PERFORMANCE_REPORT.md` for telemetry.

Comparison baseline phase: BERTScore-style CUDA token alignment, local LLM citation selection and critic-deletion-inspired comparator were added behind explicit non-smoke manual execution. The suite remained at 45 passed. These three selectors have synthetic unit coverage but have not been run as research experiments or verified against exact published baseline code.

Official ALCE integration phase: pinned source checkout at `246c476a4edfc564266b7346b6e29ef4861ae937`, installed only missing lightweight import dependencies, and generated `uv.lock`. The original `eval.py --no_rouge` path passed a synthetic integration test. BERTScore-style alignment separately completed one synthetic CUDA inference (`1.0` for an identical sentence pair). No official citation AutoAIS, cross-model, pilot, ablation or full benchmark was launched.

Manual analysis phase: implemented question-level paired bootstrap intervals, sign-flip randomization, paired effect size and Holm correction for completed manual benchmarks; the command refuses smoke/pilot. Report generation now exports defined core quality and latency figures as PNG/SVG/PDF; human-labeled risk-coverage does the same when labels exist. No full-run statistical analysis was executed. Latest synthetic suite: 48 passed.

Research handoff phase: created the remaining named Markdown research documents and a requirement audit. Generated a one-page implementation-status report in DOCX/PDF; its PDF was rendered and visually inspected. DOCX render could not run because the available renderer lacked pdf2image and LibreOffice is not installed; the prior Word COM attempt had stalled. The dashboard exposes stored claims, evidence edges, actions, metrics, filters and downloads. No research experiment was launched by documentation or dashboard changes.

Dashboard follow-up: reviewers now receive the full displayed evidence pool in blinded exports. The dashboard exposes a manually clicked one-question demo through the actual CUDA pipeline, with no startup inference and no research-result manifest. Its UI path has not yet been exercised end to end. Final synthetic suite after this change: 48 passed.

Final CECR guard: a candidate without an actual hard-negative edge or validated perturbation no longer passes contrastive verification by comparison with zero. The latest synthetic suite passed 49 tests. `smoke-contrastive-final` completed all five methods on the same reserved ASQA ID in 21.18 seconds with full Ollama GPU placement; immediate resume skipped recomputation. The ledger still contains one distinct ID. This validates execution only, not effectiveness.

Metric and plotting phase: conditional gold-source retrieval precision/recall@K, MRR and nDCG were added; no values are produced for current ALCE rows without relevance labels. Manual reports now include question-level latency percentiles, decision categories and before/after claim plots; human annotation analysis adds calibration and confusion plots. Latest synthetic suite: 51 passed. No full benchmark or human-label analysis was run.

RAGTruth source audit: pinned official source checkout at `c103204b9ce28d6bbad859304bf30de72b8ed8fe`, matching the downloaded data revision. Added a manual-only score command reproducing its baseline case-level precision/recall/F1 formula from stored predictions; word-overlap remains labeled a proxy because detector spans are sentence-level. The suite passed 52 synthetic tests. No RAGTruth research run or hosted inference was launched.

Dashboard verification: Streamlit's test harness rendered startup and the manually enabled one-question form with zero exceptions; the inference button was not clicked. Added ReClaim, CiteFix and RAGTruth published figures to the literature comparison with their distinct metric scopes. No research result was inferred from these published values.
