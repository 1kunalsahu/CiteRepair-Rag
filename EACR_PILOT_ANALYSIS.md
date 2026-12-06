# EACR development pilot analysis — 6 December 2026

Run `eacr-pilot-dev-10-v2` completed **10/10 preselected ASQA development questions** (offsets 70–79), with zero failed questions. It is a development pilot, not the untouched final evaluation, an official ALCE score, or evidence of safe claim editing. All ten methods used the same original answer and five-document evidence pool within each question. The prior partial `eacr-pilot-dev-10` remains unchanged at 9/10. The new manifest verifies and reuses nine original answer logs; question `4965896127144803833` had no checkpoint-bound answer event and was regenerated. Downstream stages were recomputed under the new source hash and `bounded-evidence-edit-v2-verified-quotes` protocol.

## Primary results

These are **pooled integer-count, independent NLI proxy** metrics across 28 claims. They are neither question-level macro means nor human/official ALCE results. The baseline has 13 evaluator-supported and 15 evaluator-unsupported kept claims. The EACR arms made no content edits.

| Method | Faithfulness | UCR | Citation F1 | F1 change vs unchanged |
|---|---:|---:|---:|---:|
| Original RAG (UNCHANGED) | 46.43% | 53.57% | 52.38% | — |
| SCR | 46.43% | 53.57% | 60.00% | +7.62 pp |
| NCR | 46.43% | 53.57% | 61.90% | +9.52 pp |
| CECR | 46.43% | 53.57% | 61.90% | +9.52 pp |
| MEGCR | 46.43% | 53.57% | 61.90% | +9.52 pp |
| SCCR | 46.43% | 53.57% | 61.90% | +9.52 pp |
| EACR_CITATION | 46.43% | 53.57% | 61.90% | +9.52 pp |
| EACR_CRITIC_REMOVE | 46.43% | 53.57% | 61.90% | +9.52 pp |
| EACR_CRITIC_REPAIR | 46.43% | 53.57% | 61.90% | +9.52 pp |
| EACR_FULL | 46.43% | 53.57% | 61.90% | +9.52 pp |

The baseline had 11 correct references among 29 cited references; SCCR/EACR had 13 among 29. Faithfulness did **not** increase because no claim was corrected or removed, and citation-only changes do not change the independent support labels. UCR therefore also stayed fixed. This pilot gives no empirical evidence that EACR editing reduces hallucinations. All EACR arms tie SCCR because the prespecified selector is SCCR and every content-edit gate abstained.

## Internal diagnostics, not primary metrics

Across 28 claim decisions, SCR changed 12 citation sets, NCR/CECR/MEGCR changed 5 each, and SCCR plus each EACR arm changed 3 each. EACR classified 11 original claims as supported with correct citation, one as supported with wrong citation, nine as insufficient evidence and seven as uncertain; none met the corroborated-contradiction editing gate. All 28 EACR edit decisions abstained. No claims were removed or corrected, so supported-claim retention was 13/13 under the independent proxy, false removal was zero observed (without any removal attempts), answer text remained complete, and no new content hallucination could be introduced by EACR content editing. These observations do not estimate removal/correction safety. Local Qwen verdicts were nine uncertain, seven supported-wrong-citation, and twelve insufficient; they are diagnostic and do not feed the independent evaluator.

The local critic made seven bounded retries across the 28 claims. Nine attempted responses contained quotes that could not be uniquely recovered from the selected source span. Two claims exhausted both attempts and received an explicit `UNCERTAIN` fallback with no proposed edit. Thus **zero unverifiable quotes were accepted**. The previously failed question completed; the old partial run and its inference logs remain intact. Every verified quote records a document ID, selected span ID, exact original-source offsets and the recovered source text. The dashboard exposes these attempts in the EACR diagnostics expander.

The run recorded 156 approximately one-second RTX 4050 telemetry samples: peak 97% utilization, **2,912 MiB** sampled VRAM, 64 °C and 78.68 W. The Ollama server log recorded `CUDA_VISIBLE_DEVICES=GPU-08428519-db5c-4b58-28d1-a48c5e10ebc8`, `GGML_VK_VISIBLE_DEVICES=-1`, `HIP_VISIBLE_DEVICES=-1`, `ROCR_VISIBLE_DEVICES=-1`, **37/37 Qwen layers offloaded**, and `runner.inference=[{ID:0 Library:CUDA}]` with about 2.6 GiB model VRAM. No AMD or CPU inference was observed; telemetry sampling may miss short peaks. Stored end-to-end latency totaled 167.15 seconds (mean 16.72 seconds per question), with nine warm reused answers; this is not cold-generation throughput.

## FEVER public-label validation and calibration scope

The authentic FEVER 2018 paper-dev validation evaluated 5,988 eligible single-gold-sentence SUPPORTS/REFUTES pairs and got **5,288/5,988 = 88.31%** accuracy. Its confusion counts (gold/predicted) were SUPPORTS/SUPPORTS 2,616; SUPPORTS/REFUTES 119; SUPPORTS/UNCERTAIN 211; REFUTES/SUPPORTS 120; REFUTES/REFUTES 2,672; REFUTES/UNCERTAIN 250. The page-disjoint paper-test validation evaluated 5,816 pairs and got **5,068/5,816 = 87.14%**; its counts were SUPPORTS/SUPPORTS 2,530; SUPPORTS/REFUTES 110; SUPPORTS/UNCERTAIN 251; REFUTES/SUPPORTS 132; REFUTES/REFUTES 2,538; REFUTES/UNCERTAIN 255. Paper-test had 6,035 materialized candidate pairs; 219 were excluded for development-page overlap. Both files record the fixed NLI entailment and contradiction decision thresholds of **0.75**. FEVER NOT ENOUGH INFO is excluded from this single-gold-sentence protocol because it has no gold supporting premise.

`configs/fever-public-support.json` contains an 86-knot development-fitted isotonic support probability map (`fever-public-support-isotonic-v1`, 5,988 examples; `human_adjudicated: false`). It is a FEVER support/refutation calibration, **not** an ASQA three-class decision threshold or safe-removal calibration. The pilot manifest records `calibration: null` and `critic_calibration: null`; the pilot did **not** consume this map and retained its configured 0.75 repair entailment and contradiction-detection thresholds. No threshold was tuned on ASQA pilot or held-out FEVER test results.

## Remaining research limits

This ten-question, 28-claim pilot is small. The local Qwen evidence-state verdict has no public-label accuracy measurement, and FEVER single-sentence verification does not validate ASQA answer deletion or factual correction. All EACR content-edit gates abstained; correction accuracy, false removal and answer-completeness performance under actual edits remain unmeasured. The independent NLI evaluator is an automatic proxy, and unsupported under its threshold does not establish ground-truth hallucination. RAGTruth span detection, controlled corruption, the 50-question development comparison and the predeclared untouched final cohort remain unexecuted. Do not infer effectiveness or select thresholds from these pilot scores.

Artifacts: `results/eacr-pilot-dev-10-v2/primary_metrics.csv`, `primary_metrics.json`, `comparison.json`, `manifest.json`, `checkpoint.json`, ten `questions/*.json` traces and GPU telemetry. The shareable archive `EACR_PILOT_COMPLETE_RESULTS.zip` packages these and the FEVER/public-protocol documents without committing experiment outputs or model weights.
