# Methodology and implementation map

## Verified quote provenance in the completed EACR development pilot

The local Qwen critic now receives deterministic selected-span IDs, document IDs and original-source offsets. A cited quote is accepted only when one contiguous original-source substring can be recovered within the named selected span after NFKC/whitespace normalization. Punctuation, word changes or ambiguous matches are invalid. After two malformed structured responses, the critic returns `UNCERTAIN` and records the failed attempts; citation repair may proceed, but content correction/removal cannot use that verdict. The new run manifest identifies this protocol as `bounded-evidence-edit-v2-verified-quotes`; the underlying conservative edit gate and five legacy citation selectors remain unchanged. The user-authorized 10-question development pilot completed 10/10 but all EACR edit gates abstained. FEVER public-label calibration is a separate support/refutation protocol and was not consumed by this pilot. See [pilot analysis](../../EACR_PILOT_ANALYSIS.md) for actual independent-proxy metrics and limitations.

## Proposed EACR extension and implementation boundary

The latest extension proposes `RAG -> contextual atomic claims -> existing SCCR citation repair -> claim-specific evidence recovery -> semantic/exact/entity/number/time/NLI/local-LLM verification -> adaptive claim decision -> minimal correction or safe removal -> supported-claim and answer-completeness checks -> independent evaluation`. The five legacy selectors stay unchanged. All four EACR arms are manual-only and use the same answer and five-document pool. They classify the **original** citation into six evidence states and use sequential local Qwen evidence-span verdicts. Manual development runs may compare CECR and MEGCR selectors with `--eacr-selector`; no default was tuned on v7 outcomes. The quote validator rejects spans absent from the source. A local verdict only corroborates two independent explicit conflicts; it is neither a truth label nor the independent evaluator. Correction is currently limited to one corroborated numeric token in a functional relation, followed by repair-NLI reverification and fresh independent post-edit evaluation. Removal requires at least one other supported answer claim and never follows low entailment alone. Unhandled cases abstain. These operational gates are synthetically tested, **not** empirically validated for safe ASQA editing. See [EACR audit](EACR_PUBLIC_LABELS_AUDIT.md).

```mermaid
flowchart LR
 A[Original cited RAG answer] --> B[Contextual atomic claims]
 B --> C[Legacy SCCR citation selector]
 C --> D[Claim-specific reranking in shared evidence pool]
 D --> E[Multisignal verifier and quoted local critic]
 E --> F{Conservative adaptive decision}
 F -->|supported| G[Preserve exact claim]
 F -->|wrong citation| H[Repair citation]
 F -->|two-source contradiction| I[Single-number correction or guarded removal]
 F -->|insufficient or uncertain| J[Flag or abstain]
 I --> K[Repair-NLI reverification and independent post-edit evaluation]
 G --> L[Independent evaluation]
 H --> L
 J --> L
 K --> L
```

The [public FEVER protocol](../../src/citerepair/public_protocol.py) uses published single-sentence gold evidence only and a source-disjoint paper-test subset; the [controlled builder](../../src/citerepair/controlled.py) records machine-checked negative provenance separately from natural ASQA/RAGTruth results. RAGTruth `implicit_true` and ambiguous spans are not safe-removal labels. Primary displays retain only Faithfulness, UCR and Citation F1; retention, correction, deletion and completeness belong in diagnostics. Public calibration and edit safety remain unmeasured until manual research runs.

The proposal source [proposal_content.json](proposal_content.json) contains objectives, formulations, methods, metrics and protocols. The rendered proposal includes native Word footnotes, a pipeline diagram and mathematical figures. [DECISIONS.md](../../DECISIONS.md) records operational deviations and limitations.

The prespecified main table has only [Faithfulness, UCR and Citation F1](EVALUATION_METRICS.md). Claims are evaluated against title-aware selected evidence independently of their assigned citations; citation scoring separately checks the assigned minimum sufficient atomic cover. All three are local NLI proxies, not official ALCE or human scores. Citation-only repair and critic flags cannot alter Faithfulness or UCR when claim text and the evidence pool remain fixed. Critic removal is a distinct condition with supported-claim-retention and empty-answer safeguards. The [evaluator validation report](EVALUATOR_VALIDATION_REPORT.md) documents the corrected smoke disagreement and residual model bias.

| Component | Implementation |
| --- | --- |
| Data checksums and normalization | [data.py](../../src/citerepair/data.py) |
| CUDA-only models and sequential release | [gpu.py](../../src/citerepair/gpu.py), [models.py](../../src/citerepair/models.py) |
| BM25 + dense + RRF + reranking | [retrieval.py](../../src/citerepair/retrieval.py) |
| Immutable spans / citation parsing | [claims.py](../../src/citerepair/claims.py) |
| SCR / NCR / CECR / MEGCR / SCCR | [repair.py](../../src/citerepair/repair.py) |
| Factual cues and evidence spans | [factual.py](../../src/citerepair/factual.py) |
| End-to-end atomic claim pipeline | [pipeline.py](../../src/citerepair/pipeline.py) |
| Independent proxy metrics | [evaluation.py](../../src/citerepair/evaluation.py) |
| Smoke budget, manifests, checkpoints, resume | [experiments.py](../../src/citerepair/experiments.py) |
| Manual calibration / corruption / reports | [analysis.py](../../src/citerepair/analysis.py) |
| Blinded annotation / agreement / risk-coverage | [human.py](../../src/citerepair/human.py) |
| Official ALCE-format export and guarded STR-EM | [alce_official.py](../../src/citerepair/alce_official.py) |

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

CECR records number, date, quantity, entity, relation, qualifier and negation cues on selected evidence spans. It marks explicit same-entity/relation conflicts conservatively. Its configurable score weights entailment and semantic relevance against contradiction and mismatch; the margin compares a candidate with the most semantically similar non-entailing alternative. A claim-perturbation margin is used only for validated functional-year examples. A candidate with neither a real hard negative nor a validated perturbation abstains instead of comparing against zero. The cues do not establish universal factual consistency, and no weights have been development-calibrated.

MEGCR and SCCR additionally send any proposed multi-document citation set to the repair NLI model as a combined premise against the full original sentence. An unverified proposed replacement is deferred and recorded. A combined-passage NLI judgment remains a proxy for compositional reasoning; the independent evaluator's multi-evidence metric still uses per-atom support and is labeled accordingly. NLI rejects inputs over 512 tokens instead of silently truncating decisive evidence.

For a selected set $S$, MEGCR minimizes $|S| + \lambda R(S)$ subject to atomic evidence coverage and the maximum-citation bound. $R(S)$ is the mean across atoms of the lowest selected-edge value of $(1-\mathrm{entailment}) + \mathrm{contradiction} + \mathrm{factual\ mismatch}$. The current bounded exact enumeration is practical for the configured five passages and three-citation limit; it is not a general scalable graph solver. SCCR-Lite skips graph optimization, while SCCR-Full invokes it for citation-set selection. Default SCCR uses the full behavior.

The lexical, contextual-token-alignment, LLM-selection and critic-deletion comparison selectors are local methodological approximations. The [manual execution guide](../experiments/EXPERIMENT_EXECUTION_GUIDE.md) names each one explicitly. Official ALCE-format export and the original evaluator's lightweight STR-EM invocation are separate from independent NLI proxy evaluation. Official AutoAIS citation scoring remains blocked pending verified full CUDA placement of its verifier and compatible evaluator dependencies.
