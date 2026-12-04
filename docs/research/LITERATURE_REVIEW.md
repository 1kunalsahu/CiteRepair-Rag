# Literature review and novelty audit

Reviewed 2026-12-04. This is a targeted review, not an exhaustive systematic review.

| Work | Relevance | Difference or caution |
| --- | --- | --- |
| [ALCE, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.398/) | Cited generation and evaluation protocol | Current lightweight NLI proxies do not reproduce official AutoAIS. |
| [RARR, ACL 2023](https://aclanthology.org/2023.acl-long.910/) | Post-generation evidence research and revision | Citation-only mode imposes a stricter text-preservation invariant; this alone is not evidence of novelty. |
| [FActScore, EMNLP 2023](https://arxiv.org/abs/2305.14251) | Atomic fact evaluation | Current atomic extraction can err and needs human auditing. |
| [RAGTruth, ACL 2024](https://aclanthology.org/2024.acl-long.585/) | Hallucination labels independent of citation repair | Sentence-level overlap adapter is not the official word-level protocol. |
| [CiteFix, ACL Industry 2025](https://aclanthology.org/2025.acl-industry.23/) | Direct citation-correction predecessor; distinguishes miscitation from hallucination | Broad citation-repair motivation already exists. Compare mechanisms and objectives carefully. |
| [ReClaim, Findings NAACL 2025](https://aclanthology.org/2025.findings-naacl.55/) | Interleaves reference and claim generation, with trained/decoding-constrained variants | Its generation-time attribution differs from post-generation claim-preserving repair. |

The provisional contribution is the tested combination of selective abstention, hard-negative evidence checks and minimum citation covers with explicit laundering/preservation reporting under constrained local hardware. No claim of being the first, state of the art, or statistically superior is justified. Expand attribution/selective-prediction prior-art coverage before submission.

## Published metric context

Selected ALCE Table 7 ASQA GTR+VANILLA values (percent), printed p. 6472 / PDF p. 8:

| Model and passages | Correctness EM recall | Citation recall | Citation precision |
| --- | ---: | ---: | ---: |
| LLaMA-13B, 3 passages | 26.9 | 10.6 | 15.4 |
| Vicuna-13B, 3 passages | 31.9 | 51.1 | 50.1 |
| LLaMA-2-Chat-13B, 5 passages | 35.2 | 38.4 | 39.4 |
| ChatGPT, 5 passages, 4K | 40.4 | 73.6 | 72.5 |
| GPT-4, 5 passages, 8K | 41.3 | 68.5 | 75.6 |

Source: [ALCE paper, Table 7](https://aclanthology.org/2023.emnlp-main.398.pdf). These are published historical scores, not measurements from this project. Different generator, retrieval, prompts and evaluator prevent direct numerical ranking against the local proxy metrics.

CiteFix's reported relative overall accuracy improvement belongs to its own product/task metric and is not an ALCE citation score. Do not merge unlike metrics into a leaderboard or use a literature value as an expected project result.

## Additional published figures with distinct denominators

| Publication | Reported figure | Source metric and scope |
| --- | ---: | --- |
| [CiteFix](https://aclanthology.org/2025.acl-industry.23/) | 15.46% relative improvement | Overall accuracy of its RAG system, not ALCE citation F1 |
| [ReClaim](https://aclanthology.org/2025.findings-naacl.55/) | Approximately 90% citation accuracy in abstract | Trained/interleaved attribution setting, not this project's post-hoc selector |
| [RAGTruth](https://aclanthology.org/2024.acl-long.585.pdf#page=7) | 78.7% overall response-level hallucination-detection F1 | Fine-tuned Llama-2-13B baseline in Table 5 |
| [RAGTruth](https://aclanthology.org/2024.acl-long.585.pdf#page=7) | 63.4% overall response-level hallucination-detection F1 | GPT-4 Turbo prompt baseline in Table 5 |

These are source-reported values from different tasks, generators and evaluation protocols. None is a measured CiteRepair-RAG result, and no cross-paper rank is inferred.
