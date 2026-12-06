# Experiment and validation log

## 2026-12-06 user-authorized EACR development pilot recovery

Stored `eacr-pilot-dev-10` remains partial 9/10. Its failed question `4965896127144803833` produced a local critic quote with an inserted period in `the. Inca Empire`; the actual source reads `the Inca Empire`. After source-span validation and bounded uncertain fallback, synthetic unit/integration tests passed 126/126. CUDA server validation passed. Fresh source-hashed `eacr-pilot-dev-10-v2` reused nine verified original answers and regenerated only the previously failed question, then completed 10/10 with zero failures. Report generation succeeded; the run had seven local-critic retries, two uncertain quote-validation fallbacks, zero EACR removals/corrections and 28 evaluated claims. Pooled proxy Faithfulness/UCR/Citation F1: unchanged 46.43%/53.57%/52.38%; SCCR and all EACR variants 46.43%/53.57%/61.90%. This is a development pilot, not final research evaluation. Authentic FEVER paper-dev verification was 5,288/5,988 and page-disjoint paper-test 5,068/5,816 at fixed 0.75 thresholds; the development isotonic map was not used in the ASQA pilot. No larger benchmark, final cohort, ablation or cross-model run was launched.

## 2026-12-06 recovery validation

Read-only public-data audit verified 145,449 FEVER train, 9,999 each paper-dev/test, 17,790 RAGTruth responses and zero RAGTruth train/test source-ID overlap. Of 6,035 materialized single-gold-sentence paper-test candidates, 219 were excluded for development-page overlap, leaving 5,816 page-disjoint candidates before token-length filtering. The 50-question ASQA final cohort and stored dataset digest validated without execution. Bounded manual-only EACR edit arms and preservation/evaluation safeguards were added. Synthetic unit/integration tests: 123 passed, 0 failed; dashboard AppTest: zero exceptions. No public calibration, RAGTruth scoring, pilot, benchmark, ablation, cross-model run, or additional ASQA smoke question was executed. Prior synthetic CUDA diagnostic is recorded in the GPU report; no new telemetry measurement was made.

## 2026-12-05 read-only audit and synthetic validation

Inspected historical `benchmark-v7-50` and `critic-dev-20`; did not regenerate any ASQA answer or run a pilot, benchmark, public-label calibration, ablation or cross-model experiment. Ran synthetic CUDA NLI controls on the RTX 4050 for both pinned verifier models; exact/paraphrase support and numerical/entity/date/negation perturbations behaved as documented in the [audit](docs/research/EACR_PUBLIC_LABELS_AUDIT.md). Prepared FEVER data and recorded RAGTruth provenance without inference. Unit/integration suite: 120 passed, 0 failed at this checkpoint. The cumulative ASQA smoke ledger was untouched.

## 2026-12-05 benchmark-v6 read-only diagnosis and synthetic validation

Inspected stored 46/50 partial benchmark and four failed inference logs. Claim-preservation failures reproduced from both stored answers by synthetic citation insertion; corrected renderer preserves citation-stripped bytes. Full multi-source DeBERTa pairs in two failed answers measured 740 and 520 tokens; complete selected windows measured 248 and 113 tokens with claim-term coverage. Repair critic categories across 114 stored claims: 61 supported, 31 insufficient, 21 uncertain, one contradictory, zero removed. CECR/MEGCR and SCCR citations differed on 13 claims. Read-only answer provenance verified 46 reusable logs; exactly four failed IDs require new-run regeneration. Synthetic suite: **101 passed, 0 failed**. Streamlit stored-run test harness: **0 exceptions**. No new ASQA inference, pilot, benchmark, ablation or cross-model run was executed.

## 2026-12-05 stored pilot-v5 verifier audit

Read-only pilot-v5 checkpoint: complete 10/10. Pooled independent-NLI proxy Faithfulness/UCR 50%/50%; Citation F1 55% unchanged, 56.41% SCR, 60% NCR, 65% CECR/MEGCR/SCCR. Across 26 claims, repair/evaluator support pairs were 10 both supported, 8 neither supported, 5 repair-only, 2 evaluator-only and 1 repair-conflicting/evaluator-supported. Virginia documents 1 and 2 explicitly contain the 34-state-park sentence within title-aware selected spans. All ten answer logs passed strict read-only reuse verification for a paired critic run. The new critic rules classified 15 supported, 6 insufficient, 5 uncertain and zero automatic removal candidates on stored outputs; paired rendering produced no answer differences. Synthetic suite: 93 passed, 0 failed. Streamlit test harness: three primary cards, pooled caption, zero exceptions. No pilot, benchmark or model inference was executed by the agent.

## 2026-12-05 stored pilot-v4-10 citation audit

Read-only inspection: checkpoint complete 10/10. Question `-4633355453516911545` had leading `[3]` and `[4]` attached backward; corrected segmentation yields `[1]`, `[3]`, `[4]`. Question `1650309494326541834` had historical SCCR text `according to evidence [2] and .`; corrected rendering produces `according to evidence [2].` from the stored draft and decisions. Its atomic extraction omitted the management departments. Seven of 26 historical parent claims fail the new content-coverage guard. All ten stored answer logs passed hash/provenance reuse validation; read-only rendering of all 60 stored method outputs raised no errors. Synthetic suite: 86 passed, 0 failed. Streamlit test harness displayed three primary cards and the pooled caption with zero exceptions. No new pilot, benchmark, ASQA inference or GPU model load was performed.

## 2026-12-05 stored pilot-v3-10 extraction audit

Read-only inspection: nine completed, failed ID `1562758409663917015`, zero remaining. Failed extraction returned valid JSON but six entries for two parent IDs: `0,0,0,0,1,1`; Ollama reported `stop`, 191 prompt and 185 output tokens. All nine completed extraction logs have the expected unique IDs; two completed outputs record earlier sentence fallbacks. All ten answer logs passed strict read-only reuse validation. Generated a separate 9/10 partial-inspection report from stored metrics only. Synthetic tests passed 80/80 before final handoff; no pilot or new ASQA inference was run.

## 2026-12-05 generation failure investigation

Read-only audit of the user-run `pilot-v2-10`: three questions complete; fourth ID `-881464876144297194` failed with `done_reason=length`. Stored request: 836 prompt tokens, 768/768 generated tokens, 2,048 context, 128 batch, 13.35 s, about 59.4 tokens/s. Server log recorded no prompt truncation and full 37/37 CUDA layer placement. Historical telemetry peaked at 2,800 MiB, 97% utilization, 60 °C and 78.53 W. No historical result was modified.

Synthetic GPU compatibility: 8,192-context Qwen load remained fully on RTX 4050 (`size_vram=size=3,181,085,982` bytes); `nvidia-smi` showed 3,139 MiB. Synthetic two-plus-two requests established that non-thinking flags do not reliably suppress reasoning in this installation. These were not ASQA or research experiment requests.

Synthetic tests after implementation: 64 passed, 0 failed in the first unrestricted run. No pilot or new ASQA smoke question was executed. The user must manually initiate `pilot-v3-10` under the new code/config and review checkpoint coverage before reporting results.
