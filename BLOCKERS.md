# Blockers and limitations

- The one-question smoke completed on the reserved ASQA ID. Earlier malformed extraction attempts remain in logs. Independent NLI classified both smoke claims unsupported; smoke does not establish repair quality.
- The latest smoke found one atomic-extraction omission (year 1958). A recorded sentence fallback preserved it, but extraction quality still needs manual review and stronger semantic validation.
- The proposal PDF was generated independently from the same content source and its six pages inspected. Word COM rendering of the DOCX stalled; DOCX page layout is still unverified.
- Calibrated SCCR thresholds require manually collected held-out labels. No calibration or automatic tuning is authorized.
- Official ALCE scoring and full-scale retrieval/evaluation have not been verified; current independent NLI metrics are proxies.
- A complete method/metric audit against the original master prompt remains, including richer entity/temporal/qualifier/causal mismatch, evidence spans, all listed ablations, human annotation export and official ALCE metric execution. Combined-premise multi-source verification is implemented but not yet exercised by the one-question smoke. Current evaluator outputs are sentence-level automatic proxies.
