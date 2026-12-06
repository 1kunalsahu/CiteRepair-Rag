# RTX 4050 CUDA performance report

## 2026-12-06 authorized EACR development pilot

`results/eacr-pilot-dev-10-v2` completed ten preselected ASQA development questions with 156 approximately one-second GPU telemetry samples. Sampled maxima: 97% utilization, 2,912 MiB allocated VRAM of 6,141 MiB, 64 °C and 78.68 W. The dedicated Ollama server log for this interval shows the RTX 4050 UUID `GPU-08428519-db5c-4b58-28d1-a48c5e10ebc8`, CUDA backend, disabled Vulkan/AMD visibility, Qwen3-4B 37/37 layers offloaded and CUDA-only inference. There is no evidence of CPU or AMD model inference; telemetry sampling can miss short peaks. The stored 167.15-second total and 16.72-second mean are mixed cached/uncached end-to-end question latencies: nine original answers were reused and one regenerated. They are not cold generation throughput or a batch/context optimum. The 4,096 context / 1,536 output / 128 prompt-batch configuration remained fixed; no tuning sweep was performed. See [pilot analysis](../../EACR_PILOT_ANALYSIS.md).

## 2026-12-06 public-label diagnostic continuation

The synthetic pinned-model diagnostic in `scripts/diagnose_nli.py` ran on the selected RTX 4050 as `cuda:0`. It checked the configured NLI label mapping, premise/hypothesis order, raw logits and softmax for exact support, paraphrase, numerical, entity, temporal and negation examples. A read-only `nvidia-smi -L` recheck returned UUID `GPU-08428519-db5c-4b58-28d1-a48c5e10ebc8`; `ollama ps` showed no currently loaded model, so no new Ollama placement assertion is made. The stored Resident Evil 7 trace remains a contextual false negative with 0.018302 repair-NLI entailment despite a near-verbatim supporting span. This diagnostic did not rerun that benchmark question, measure a throughput optimum, or execute public-label calibration. No new VRAM peak or generation-speed measurement was collected in this continuation; the prior measurements below remain the latest actual telemetry.

Updated 2026-12-05. Device: NVIDIA GeForce RTX 4050 Laptop GPU, UUID `GPU-08428519-db5c-4b58-28d1-a48c5e10ebc8`, 6,141 MiB reported VRAM, manufacturer maximum power rating 140 W. System RAM: 16 GB. NVIDIA is selected via `CUDA_VISIBLE_DEVICES`; no AMD inference, Vulkan, ROCm or DirectML execution is configured. The dedicated Ollama server log confirms CUDA discovery and the disabled alternative backends.

## Measured one-question smoke, not an optimization sweep

Configuration: Qwen3-4B Q4 through Ollama; 2,048 context, 128 prompt batch tokens, one request at a time. Run: `results/smoke-20261205` using one reserved ASQA question. The model occupied 2,675,410,206 of 2,675,410,206 bytes reported for full GPU placement by Ollama; `ollama ps`/API use the same placement basis. End-to-end question time was 67.66 s, including retrieval and sequential model stages. Answer generation decoded 634 tokens in 18.74 s (33.83 tokens/s); atomic extraction decoded 87 tokens in 2.38 s (36.61 tokens/s). These are single-run measurements, not sustained throughput estimates.

The 61 one-second `nvidia-smi` telemetry samples recorded maximum GPU utilization 98%, maximum allocated VRAM 2,671 MiB, maximum temperature 52 C and maximum observed power draw 34.43 W. Telemetry sampling can miss peaks. The model was unloaded after the run; post-run memory was 0 MiB. GPU power limits and clocks were not modified.

No batch/context sweep or optimization claim is made. Such tuning requires manual initiation under the project execution policy. The independent NLI proxy found no supported smoke claims; this does not measure methodology quality.

## Revalidation after metric changes

The same reserved ASQA ID was rerun in `results/smoke-metric-audit`; no new question was added to the ledger. End-to-end elapsed time was 30.20 s with warmed caches. Qwen generation decoded 634 tokens in 19.74 s (32.12 tokens/s); claim extraction decoded 87 in 2.60 s (33.52 tokens/s). Ollama again reported full placement at 2,675,410,206/2,675,410,206 bytes. The 28 telemetry samples reached 98% utilization, 2,750 MiB VRAM, 52 C and 34.73 W. Warm-cache and cold-start times are not interchangeable. Checkpoint resume skipped the completed question.

The same ID was rerun after adding the numeric-detail extraction guard in `results/smoke-atom-guard` (51.32 s). Ollama again reported full GPU placement. One atomic output omitted 1958; the run logged a fallback to the original sentence. This run validates that specific guard, not the general accuracy of atomic decomposition.

After CECR scoring and NLI length-guard changes, `results/smoke-cecr-guard` completed on the same ID in 18.86 s with warmed generation and embedding caches. It recorded factual-mismatch features and full GPU placement. This cached time must not be compared with cold-start or uncached inference throughput.

The latest same-ID smoke, `results/smoke-joint-check`, completed in 15.41 s with warmed caches. It exercised the current five-method pipeline but did not require multi-source verification on this question.

## Selective-repair and offline-load validation

After factual, CECR, MEGCR and SCCR changes, `results/smoke-selective-audit` completed on the same reserved ASQA ID in 102.57 s. Locally cached Hugging Face model loading nevertheless attempted optional network metadata requests and spent much of this time retrying. The implementation was changed to force offline Hugging Face inference after revisions are pinned and downloaded. `results/smoke-offline-validation` then completed on the same ID in 20.15 s with warm caches; an immediate `--resume` verified the completed checksum and skipped inference. The persistent ledger still contains only one distinct ASQA ID.

The offline run recorded full Ollama GPU placement (2,675,410,206/2,675,410,206 bytes). Nineteen one-second telemetry samples reached 97% utilization, 2,750 MiB allocated VRAM, 52 C and 75.86 W. The one-question run had one recorded atomic-extraction fallback. These measurements validate execution at the fixed 2,048 context / 128 prompt-batch setting, not an optimum, comparative citation quality or sustained throughput. Sampling can miss peaks.

After correcting the no-negative CECR guard, `results/smoke-contrastive-final` completed on the same reserved ASQA ID in 21.18 s with warm caches; immediate resume verified the stored result and skipped computation. All five core selectors ran. Ollama again reported full placement (2,675,410,206/2,675,410,206 bytes). Twenty telemetry samples reached 97% utilization, 2,750 MiB VRAM, 49 C and 76.24 W. One atomic-extraction fallback remained. The ledger contains one distinct ID. No pilot, tuning sweep, ablation or secondary-model research inference was run.

## 2026-12-05 generation reliability measurement

The user-run `pilot-v2-10` used 2,048 context / 768 output / batch 128. Its fourth request had 836 prompt tokens and stopped at exactly 768 output tokens (`length`) after 13.35 s, approximately 59.4 output tokens/s. Those tokens include leaked Qwen reasoning, so this is not final-answer throughput. The preserved pilot telemetry peaked at 2,800 MiB VRAM, 97% utilization, 60 °C and 78.53 W. The server log recorded 37/37 layers on CUDA0 and no prompt truncation for that request.

The updated fixed policy is 4,096 context / 1,536 output / batch 128, with at most one 8,192 / 2,048 retry. A synthetic 8,192-context load showed `size_vram=size=3,181,085,982` bytes through Ollama `/api/ps`, with 3,139 MiB used on the RTX 4050 in `nvidia-smi`. This validates full placement at the retry context, not production throughput or thermal behavior. The new policy has not been manually piloted and is not labeled optimal. See [the investigation](GENERATION_RELIABILITY_REPORT.md).
## 2026-12-06 controlled FEVER development telemetry

The completed 161-example controlled run selected RTX 4050 UUID `GPU-08428519-db5c-4b58-28d1-a48c5e10ebc8` as `cuda:0`; CUDA initialization was verified, with no AMD or paid inference. The dedicated Ollama configuration requires full CUDA placement and no CPU fallback. In 347 `nvidia-smi` samples, the largest observed memory use was 2,946 MiB of 6,141 MiB, GPU utilization 99%, and temperature 58 °C. Two power samples exceeded the physical 140 W rating, indicating sensor/log artifacts; the maximum other reading was 74.84 W. Samples can miss peaks. These are mixed model-load and inference measurements, not a batch-size or context optimum.
