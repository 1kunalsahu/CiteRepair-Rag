# Prespecified primary research metrics

The primary comparison contains exactly **Faithfulness**, **Unsupported-Claim Rate (UCR)** and **Citation F1**. Every value is an independent claim-level NLI **proxy** until external human or official evaluation is performed. One-question smoke values are diagnostics, not research effectiveness estimates. Reports pool integer counts over a completed run rather than averaging question ratios. For example, if two questions contain one and nine evaluable claims, with one supported claim each, pooled Faithfulness is 2/10 = 20%, whereas the question-level macro average is (100% + 11.11%)/2 = 55.56%. All primary tables, figures and dashboard comparisons use the pooled form; question-level ratios belong only in diagnostics.

Let K be evaluable claims retained in the actual final answer. Each receives exactly one label: supported by the permitted retrieved pool, contradicted by anchored evidence without complete support, or unsupported. Separate atoms can be covered by different sources, but this atomic-cover proxy does not establish joint logical entailment for a single atom.

| Metric | Definition | Undefined case |
| --- | --- | --- |
| Faithfulness | supported claims in K / number of claims in K, regardless of assigned citations | No retained evaluable claims |
| UCR | (unsupported + contradicted claims in K) / number of claims in K | No retained evaluable claims |
| Citation precision | assigned references in a minimum sufficient atomic-evidence cover / all assigned references | No assigned references |
| Citation recall | supported claims in K with a sufficient assigned citation set / all supported claims in K | No supported retained claims |
| Citation F1 | harmonic mean of citation precision and recall | Either component undefined |

The citation set must cover every atom. Missing or invalid references cannot contribute. Multiple sources may cover different atoms. Redundant references lower precision. The earlier implementation credited a source supporting only one atom even if the complete claim lacked adequate citations, and divided recall by all kept claims including unsupported ones. Evaluator version title-aware-span-nli-v2 corrects those definitions. Irreducibly joint evidence for a single atom still requires independently scored combined premises or human review.

When all retained evaluable claims have one of the three labels, Faithfulness + UCR equals one. Both are null for an empty answer; deleting every claim cannot receive a perfect score. Supported-claim retention, deletion rate and remaining claim counts are internal safeguards for critic removal. Citation-only and critic-flag modes leave the answer claims and evidence pool fixed, so cannot alone improve Faithfulness or UCR. Critic removal can change both and must be evaluated separately.

The independent evaluator uses cross-encoder/nli-MiniLM2-L6-H768, with weights distinct from repair's cross-encoder/nli-deberta-v3-small. Evidence is passed as document title plus selected span, in premise–hypothesis order. Labels come from each pinned model's id2label configuration. Inputs over 512 tokens fail rather than silently truncate. Model revision, code digest, three thresholds, raw probabilities, evidence and integer denominators accompany experiments. The local Citation F1 is not official ALCE AutoAIS or human verification.

Citation precision/recall components, false repairs, laundering, supported-claim retention, preservation, latency, GPU use, calibration, correctness and retrieval scores remain in diagnostics and supplementary analyses.
