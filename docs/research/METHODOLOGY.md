# Methodology and implementation map

The proposal source [proposal_content.json](proposal_content.json) contains objectives, formulations, methods, metrics and protocols. The rendered proposal includes native Word footnotes, a pipeline diagram and mathematical figures. [DECISIONS.md](../../DECISIONS.md) records operational deviations and limitations.

| Component | Implementation |
| --- | --- |
| Data checksums and normalization | [data.py](../../src/citerepair/data.py) |
| CUDA-only models and sequential release | [gpu.py](../../src/citerepair/gpu.py), [models.py](../../src/citerepair/models.py) |
| BM25 + dense + RRF + reranking | [retrieval.py](../../src/citerepair/retrieval.py) |
| Immutable spans / citation parsing | [claims.py](../../src/citerepair/claims.py) |
| SCR / NCR / CECR / MEGCR / SCCR | [repair.py](../../src/citerepair/repair.py) |
| End-to-end atomic claim pipeline | [pipeline.py](../../src/citerepair/pipeline.py) |
| Independent proxy metrics | [evaluation.py](../../src/citerepair/evaluation.py) |
| Smoke budget, manifests, checkpoints, resume | [experiments.py](../../src/citerepair/experiments.py) |
| Manual calibration / corruption / reports | [analysis.py](../../src/citerepair/analysis.py) |

```mermaid
flowchart TD
 A[ALCE supplied candidate passages] --> B[BM25 and dense retrieval]
 B --> C[RRF and cross-encoder reranking]
 C --> D[Qwen3-4B cited answer]
 D --> E[Immutable sentence spans and atomic propositions]
 E --> F[Existing citation audit and semantic/NLI graph]
 F --> G[SCR semantic selection]
 F --> H[NCR entailment selection]
 F --> I[CECR hard-negative verification]
 F --> J[MEGCR minimum evidence cover]
 F --> K[SCCR preservation and selective gate]
 K --> L[Optional unsupported-claim flag/removal]
 G --> M[Independent evaluator]
 H --> M
 I --> M
 J --> M
 L --> M
 M --> N[Results, provenance, checkpoint and telemetry]
```

The five methods are independently selectable functions over common initial answer/features. The graph is a bipartite atom-evidence relation with bounded exact cover selection. SCCR's default score is uncalibrated; held-out isotonic calibration requires human labels and manual initiation. This is a proposed operationalization of the user's method descriptions, not a reproduction of a pre-existing SCCR publication.

CECR now records conservative number and explicit-negation mismatch cues for each atom/evidence pair. Its configurable score weights entailment and semantic relevance against contradiction and mismatch; the margin compares a candidate with the most semantically similar non-entailing alternative. These cues do not establish full entity, temporal, qualifier or causal consistency, and no weights have been development-calibrated.

MEGCR and SCCR additionally send any proposed multi-document citation set to the repair NLI model as a combined premise against the full original sentence. An unverified proposed replacement is deferred and recorded. A combined-passage NLI judgment remains a proxy for compositional reasoning; the independent evaluator's multi-evidence metric still uses per-atom support and is labeled accordingly. NLI rejects inputs over 512 tokens instead of silently truncating decisive evidence.
