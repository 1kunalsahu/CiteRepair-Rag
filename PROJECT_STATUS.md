# CiteRepair-RAG project status

Updated 2026-12-05. The complete original master prompt is preserved in `docs/research/MASTER_RESEARCH_SPECIFICATION.md` (starting at `MASTER RESEARCH AND DEVELOPMENT PROMPT`); subsequent user amendments override conflicts. This project is a separate local Git repository. Parent workspace GPU files are preserved.

## Completed phases

- Environment: RTX 4050 CUDA UUID, VRAM, RAM, dedicated Ollama server and full Qwen3-4B Q4 GPU placement verified. Existing `uv`, Git, Ollama and CUDA PyTorch reused.
- Data and models: ASQA, ELI5 and RAGTruth downloaded and validated; four pinned Hugging Face models cached. Mistral-7B Q4 is downloaded but cross-model inference has not been run.
- Implementation: hybrid retrieval within ALCE supplied candidate pools; Qwen answer generation; atomic-claim annotation with numeric-detail guard; citation parser and text-preserving renderer; SCR, NCR, CECR, MEGCR, SCCR; independent NLI proxy evaluator; caching, atomic checkpoints, resume, guarded manual runners, dashboard and 30 synthetic tests. CECR has configurable weighted contrastive scoring and conservative number/negation mismatch cues. Proposed multi-source MEGCR/SCCR repairs receive an explicit combined-evidence NLI check; oversized NLI inputs fail rather than truncate.
- Research materials: methodology/literature review, architecture figures, DOCX proposal, six-page PDF generated from the same proposal source, and IEEE LaTeX draft. PDF pages were rendered and inspected; DOCX structure was checked but a Word page render remains pending.

## Verification state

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
