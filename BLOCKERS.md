# Blockers and limitations

- Official ALCE AutoAIS citation scoring uses a large T5 XXL verifier whose full placement on the 6 GB RTX 4050 has not been established. The adapter supports ALCE-format export and the original evaluator's lightweight STR-EM/length path; the pinned source checkout and its two missing import dependencies were installed and verified on a synthetic fixture. No CPU offload or proxy equivalence is authorized. Actual benchmark-level official scores await a manually completed benchmark.
- Human agreement, calibration, risk-coverage and research results require independent held-out reviewer labels and manually initiated benchmarks. The code paths are available but no labels or research metrics have been fabricated.

- The one-question smoke completed on the reserved ASQA ID. Earlier malformed extraction attempts remain in logs. Independent NLI classified both smoke claims unsupported; smoke does not establish repair quality.
- The latest smoke found one atomic-extraction omission (year 1958). A recorded sentence fallback preserved it, but extraction quality still needs manual review and stronger semantic validation.
- The proposal PDF was generated independently from the same content source and its six pages inspected. Word COM rendering of the DOCX stalled; DOCX page layout is still unverified.
- Calibrated SCCR thresholds require manually collected held-out labels. No calibration or automatic tuning is authorized.
- Full-scale retrieval/evaluation and actual official benchmark scores have not been run under the automatic execution boundary; current independent NLI metrics are proxies. Combined-premise multi-source verification is implemented but was not exercised by the one-question smoke. Current evaluator outputs are sentence-level automatic proxies.
- Several published baselines are implemented as explicitly named local approximations, not exact reproductions. The current one-question smoke cannot validate effectiveness, calibration, rare error cases, or generalization.
- The dashboard now has a guarded manual one-question demo over a selected ALCE evidence pool. It is not a benchmark, does not run on startup, and has not been UI-tested end to end; the CLI remains the authoritative smoke-budget and manual-research runner.
- Final-report DOCX was created but not visually paginated. The available renderer lacked pdf2image, LibreOffice is absent, and earlier Word COM rendering stalled. Its independently generated one-page PDF was visually inspected.
