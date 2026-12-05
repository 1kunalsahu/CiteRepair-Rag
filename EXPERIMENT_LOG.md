# Experiment and validation log

## 2026-12-05 stored pilot-v3-10 extraction audit

Read-only inspection: nine completed, failed ID `1562758409663917015`, zero remaining. Failed extraction returned valid JSON but six entries for two parent IDs: `0,0,0,0,1,1`; Ollama reported `stop`, 191 prompt and 185 output tokens. All nine completed extraction logs have the expected unique IDs; two completed outputs record earlier sentence fallbacks. All ten answer logs passed strict read-only reuse validation. Generated a separate 9/10 partial-inspection report from stored metrics only. Synthetic tests passed 80/80 before final handoff; no pilot or new ASQA inference was run.

## 2026-12-05 generation failure investigation

Read-only audit of the user-run `pilot-v2-10`: three questions complete; fourth ID `-881464876144297194` failed with `done_reason=length`. Stored request: 836 prompt tokens, 768/768 generated tokens, 2,048 context, 128 batch, 13.35 s, about 59.4 tokens/s. Server log recorded no prompt truncation and full 37/37 CUDA layer placement. Historical telemetry peaked at 2,800 MiB, 97% utilization, 60 °C and 78.53 W. No historical result was modified.

Synthetic GPU compatibility: 8,192-context Qwen load remained fully on RTX 4050 (`size_vram=size=3,181,085,982` bytes); `nvidia-smi` showed 3,139 MiB. Synthetic two-plus-two requests established that non-thinking flags do not reliably suppress reasoning in this installation. These were not ASQA or research experiment requests.

Synthetic tests after implementation: 64 passed, 0 failed in the first unrestricted run. No pilot or new ASQA smoke question was executed. The user must manually initiate `pilot-v3-10` under the new code/config and review checkpoint coverage before reporting results.
