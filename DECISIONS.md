# Design decisions

1. The complete original master prompt is preserved in `docs/research/MASTER_RESEARCH_SPECIFICATION.md` after its summary. Parent workspace files remain untouched. Apply the later overriding instructions to conflicts.
2. Reuse the installed CUDA PyTorch via a project virtual environment with system-site-packages. Record a resolved dependency inventory; a future clean installation can use pyproject.toml and the CUDA wheel index.
3. Use ALCE ASQA GTR top-100 and ELI5 BM25 top-100 supplied pools. Hybrid reranking is within those pools, not an index over all Wikipedia.
4. Use Qwen3-4B Q4, sequential embedding/reranker/LLM/repair-NLI/evaluation-NLI stages, and a dedicated localhost:11435 Ollama process. Downloading Mistral does not authorize running it.
5. Original sentence spans are immutable. LLM atomic propositions are analysis annotations; citation-only rendering changes numeric citation spans only. A sentence-level graph covers its atomic propositions. Conjunctive multi-hop entailment is not established merely by selecting several independently supporting documents.
6. NLI labels are read from model configuration and validated. The independent evaluator uses different weights from the repair model, but shared training-domain bias remains possible.
7. SCCR has a held-out isotonic calibration interface. Until manually labeled calibration data exists, confidence is explicitly uncalibrated; no calibrated performance claim is made.
8. All five methods share the same generated answer/features to compare citation decisions. Shared feature latency and method selection latency are recorded separately; selection-only timing is not total model cost.
9. Nullable metrics represent undefined denominators. Automatic metrics are proxies and cannot be compared directly with official ALCE/AutoAIS scores.
10. No automatic research sweep. Persistent smoke IDs cap distinct questions at ten; identical question retries are allowed for debugging/resumption. Larger runs require --manual and a non-smoke mode.
11. Read-only dashboard prevents accidental experiment launches. Calibration, report generation, paper updates and RAGTruth are explicit CLI operations.
12. Prior art includes CiteFix (ACL Industry 2025), which directly overlaps the citation-error-versus-hallucination motivation. Novelty is therefore provisional and must focus on a tested selective/contrastive/graph combination, not the broad idea of citation repair.
