# Evaluator validation, 5 December 2026

The stored smoke run contains one reserved ASQA question and two claims. Its repair verifier used a selected span; the independent evaluator used the full retrieved passage. The selected Fontaine sentence said “single tournament” while its title, **FIFA World Cup top goalscorers**, supplied the missing World Cup context. Neither stored pair exceeded the 512-token limit. The pinned configurations map class IDs 0, 1, 2 to contradiction, entailment, neutral; both models consume evidence as premise then claim as hypothesis. Their [DeBERTa](https://huggingface.co/cross-encoder/nli-deberta-v3-small) and [MiniLM](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) model cards document these conventions.

| Claim/evidence | Repair, stored span entailment | Independent, full passage entailment | Repair, title + span | Independent, title + span |
| --- | ---: | ---: | ---: | ---: |
| Pelé / document 3 | 0.992 | 0.380 | 0.988 | 0.760 |
| Fontaine / document 2 | <0.001 | 0.116 | 0.996 | 0.982 |
| Fontaine / document 5 | 0.044 | 0.010 | 0.995 | 0.776 |

These are model outputs, not human-verified probabilities. Full-document, selected-span, sentence-only and title-plus-span judgments are preserved locally in results/evaluator-diagnostics.json. Fontaine's repair rejection was strongly explained by missing title context: its assigned source was scored neutral without the title. Another unrelated soccer source received a contradiction score. The implementation now requires shared entity and relation anchors before treating high contradiction probability as a claim-level contradiction when no supporting evidence exists.

The repair and independent verifier now both use title-aware selected evidence, but retain different model weights and do not share repair decisions. Historical outputs were not overwritten. The evaluator now assigns mutually exclusive supported, unsupported or contradicted labels; uses one retained-claim denominator for Faithfulness and UCR; computes citation recall over supported retained claims; credits only a minimum sufficient atomic citation cover; penalizes invalid and redundant references; and leaves undefined ratios null. The same stored draft/evidence was reevaluated and selectors replayed without generation, retrieval or a new ASQA ID.

Previously, Faithfulness was **N/A** (unimplemented), UCR was **100%**, and Citation F1 was **0%** for each of the five smoke methods. On the corrected one-question replay, unchanged RAG and SCR, NCR, CECR, MEGCR and SCCR each have Faithfulness **100%**, UCR **0%**, Citation F1 **100%**. SCR changed Fontaine's citation from document 2 to document 5; other methods retained the original sufficient citations. These diagnostic values show no improvement over unchanged RAG and cannot establish general model accuracy or research superiority.

Synthetic tests cover title context, supported and unsupported claims, contradictions, unrelated hard negatives, multi-atom/multi-source coverage, redundancy, critic flag versus removal and empty-answer undefined scores. The initial focused suite passed 7/7; final full-suite results are recorded in PROJECT_STATUS.md.

Remaining limitations: MiniLM is a general NLI model, not calibrated truth. Some snippets have mojibake or clipped beginnings/endings. The atomic extractor previously dropped 1958 and the guard retained the original sentence, with a warning. The stored generation ended normally; output-length truncation is rejected by the adapter. Sentence removal may delete supported atoms in mixed sentences. Atomic cover cannot certify jointly sufficient evidence for a single atom.

[MiniCheck](https://github.com/Liyan06/MiniCheck) provides open grounded-factuality verifiers including Flan-T5-Large and DeBERTa variants. Its published implementation uses automatic device mapping, which cannot prove full RTX 4050 placement. It is a candidate for separately pinned CUDA-only evaluation after license, placement and held-out-label checks. It was not downloaded or selected based on these smoke scores.

The pipeline is ready for a **manually initiated diagnostic pilot** with preregistered human adjudication, but not publication claims of improvement or official ALCE citation scores. AutoAIS still lacks verified full-GPU placement of its large verifier.
