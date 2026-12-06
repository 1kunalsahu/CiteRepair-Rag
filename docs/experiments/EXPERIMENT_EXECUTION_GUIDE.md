# Manual experiment execution guide

## Controlled FEVER development and evaluator audit (2026-12-06)

The user authorized the bounded controlled development experiment and RAGTruth **train** validation. The executed controlled cohort is derived from 25 published FEVER paper-development SUPPORTS claims with at most two documents per case. Its entity, date, number, negation and relation changes are machine-generated and dual-verifier screened; they are not human REFUTES labels. The original FEVER paper-test split and untouched ASQA final cohort are excluded from method selection. The controlled outputs, checkpoint, independent-proxy metrics and per-claim decisions are stored separately under `results/controlled-fever-dev-25-v3-run/`. The source `results/controlled-fever-dev-25-v2.json` is an ignored, locally generated development dataset. A previous incomplete controlled run remains diagnostic and must not be reported as complete.

Reproduction on the same pinned local data and CUDA environment requires an explicit shell command; no setup or dashboard action runs it automatically:

```powershell
. .\scripts\Initialize-Gpu.ps1
& .\.venv\Scripts\python.exe -m citerepair.cli fever-controlled-source --output data\public\fever\controlled-source-dev-100.json --limit 100 --manual
& .\.venv\Scripts\python.exe -m citerepair.cli controlled-build --input data\public\fever\controlled-source-dev-25.json --output results\controlled-fever-dev-25-v2.json --manual
& .\.venv\Scripts\python.exe -m citerepair.cli controlled-run --input results\controlled-fever-dev-25-v2.json --output results\controlled-fever-dev-25-v3-run --manual
& .\.venv\Scripts\python.exe -m citerepair.cli ragtruth-dev --output results\ragtruth-development-v1.json --per-group 10 --manual
& .\.venv\Scripts\python.exe -m citerepair.cli evaluator-v3-replay --run-id eacr-pilot-dev-10-v2 --manual
```

The stratified 25-source subset is recorded in `data/public/fever/controlled-source-dev-25.json` with source IDs and selection provenance. Its generation from the 100-source candidate list is not automatic in the runner; preserve that file to reproduce the exact cohort. `controlled-build` writes screening probabilities and corruption metadata. `controlled-run` writes a source/config/code-hashed manifest, atomic per-example JSON checkpoints and a pooled three-metric summary; the same command resumes compatible completed examples. Any source/config/dataset change requires a new output directory. The final experimental single-source arm is named `EACR_SINGLE_SOURCE_EXPERIMENTAL` and must not be confused with the four conservative EACR variants. The RAGTruth command samples ten source-disjoint train responses per stratum (clean, unsupported, contradicted, implicit_true), stores the sampled IDs and sentence-overlap diagnostics, and never reads the test split for prediction. The evaluator replay writes a distinct `independent-evaluator-v3/` folder and never overwrites the legacy ten-question metrics. These commands can take minutes of sequential CUDA inference and require roughly 3 GB of Ollama VRAM plus transient Hugging Face allocations; actual sampled telemetry is in the result archive. Never automatically launch a larger ASQA or final-cohort run.

## Completed EACR development pilot and future manual execution (2026-12-06)

The user-authorized `eacr-pilot-dev-10-v2` completed 10/10 questions after a quote-validation fix. The old `eacr-pilot-dev-10` remains partial at 9/10 and must not be resumed under changed source. Nine old original answers were hash-verified and reused; the failed question's answer was regenerated because its answer event was not checkpoint-bound. Reports and per-question diagnostics are in `results/eacr-pilot-dev-10-v2/`; see `EACR_PILOT_ANALYSIS.md` in the repository root. These are independent-NLI development proxy results, not final or official ALCE metrics. FEVER dev/test verification and the FEVER-only isotonic map are complete, but the pilot manifest has `calibration: null` and `critic_calibration: null`.

For a repeat under **unchanged source/configuration**, initialize the NVIDIA UUID and use the exact stored run settings. `--resume` verifies completed files and skips all ten; it never recomputes completed results:

```powershell
. .\scripts\Initialize-Gpu.ps1
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --start 70 --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR EACR_CITATION EACR_CRITIC_REMOVE EACR_CRITIC_REPAIR EACR_FULL --operating-mode citation+critic --manual --run-id eacr-pilot-dev-10-v2 --reuse-answers-from eacr-pilot-dev-10 --resume
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id eacr-pilot-dev-10-v2 --manual
& .\.venv\Scripts\python.exe -m streamlit run .\dashboard.py
```

The run uses Qwen3-4B Q4 on the pinned CUDA server, one heavy model at a time, 4,096 context and 128 prompt batch tokens; the completed ten-question run stored 167.15 seconds of mixed cached/uncached end-to-end latency, not a cold-run estimate. The report writes `primary_metrics.csv`/`.json` and diagnostic figures. Its primary metrics are only Faithfulness, UCR and Citation F1. If source/config changes, use another run ID and `--reuse-answers-from eacr-pilot-dev-10-v2` for separately verified answers; never bypass manifest integrity. Run the 50-question development and untouched final cohort commands below only by a new explicit manual decision. The FEVER public-label commands below are already complete on this machine; repeat them only for a new protocol, model or dataset revision.

## EACR/public-label protocol (manual research only; 2026-12-05)

Run commands from the project root in PowerShell. Initialize every new shell with `. .\scripts\Initialize-Gpu.ps1`; start the dedicated CUDA Ollama server with `& .\scripts\Start-OllamaCuda.ps1` in its own initialized shell before any ASQA experiment. Verify logs and full GPU placement with `ollama ps`. The `fever-validate` and controlled-build commands use the pinned CUDA NLI models sequentially. None of the commands below is launched by setup, tests or dashboard startup. FEVER validation/calibration and the ten-question EACR development pilot were subsequently run under explicit user authorization, as documented above.

The official [FEVER label files](https://fever.ai/dataset/fever.html) and 2017 `wiki-pages.zip` were already downloaded to ignored `data/public/fever/`; avoid downloading them again. For a clean machine only, use `curl.exe -fL -o data\public\fever\train.jsonl https://fever.ai/download/fever/train.jsonl` and analogous `paper_dev.jsonl`, `paper_test.jsonl`, and `wiki-pages.zip` URLs. The wiki archive is approximately 1.6 GB compressed; extracted gold pages, labels, cache and logs require additional disk. The existing [RAGTruth files](https://github.com/ParticleMedia/RAGTruth) are under ignored `data/ragtruth/`. Confirm local hashes/counts and re-extract official gold evidence without inference:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli public-data-audit
& .\.venv\Scripts\python.exe -m citerepair.cli fever-extract
```

The audit writes `data/public/provenance.json`; extraction writes `data/public/fever/gold_pages.jsonl` and `gold_pages_manifest.json`. The official archive lacks 32 of 2,892 referenced pages. These remain explicit exclusions. Source-disjoint FEVER development and paper-test verifier checks are **manual calibration/evaluation**, not ASQA benchmarks:

```powershell
. .\scripts\Initialize-Gpu.ps1
& .\.venv\Scripts\python.exe -m citerepair.cli fever-validate --split paper_dev --output results\public-fever-dev.json --manual
& .\.venv\Scripts\python.exe -m citerepair.cli fever-calibrate --validation results\public-fever-dev.json --output configs\fever-public-support.json --manual
& .\.venv\Scripts\python.exe -m citerepair.cli fever-validate --split paper_test --output results\public-fever-test.json --manual
```

Development writes gold labels, predicted probabilities and confusion counts; calibration writes a FEVER-only isotonic support map with `human_adjudicated: false`; test writes separate page-disjoint coverage and confusion counts. FEVER NOT ENOUGH INFO is excluded because it has no gold premise. The test command does not tune thresholds or feed its labels into EACR. Expect minutes to hours depending on cache and GPU; monitor VRAM and temperature with `nvidia-smi`. Do not present these as ASQA Faithfulness/UCR/Citation F1.

The existing `ragtruth-score` command remains a **manual detection evaluation** on response-offset predictions. `implicit_true`, ambiguous or poor-quality spans must not be converted to safe-removal labels. For controlled corruption, first export a deterministic supported FEVER development fixture and then machine-check substitutions with both pinned NLI models. Generated results are separate from natural ASQA/RAGTruth results:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli fever-controlled-source --output data\public\fever\controlled-source.json --limit 100 --manual
& .\.venv\Scripts\python.exe -m citerepair.cli controlled-build --input data\public\fever\controlled-source.json --output results\controlled-fever-dev.json --manual
```

The source file contains FEVER SUPPORTS evidence sentence IDs and distractors. The output records original claims/citations, corruption type and seed, machine-check probabilities and explicit skipped examples. It covers wrong/missing citations, entity/number/date/negation changes and irrelevant evidence injection when applicable. Machine-checked mutations are not human-verified false claims. Runtime is proportional to supported examples and candidate distractors; start with a small manual `--limit` and watch GPU placement.

For a **new, manually initiated** ten-question ASQA EACR pilot on development questions 70-79, pairing unchanged RAG, five legacy methodologies and all four EACR arms on identical answers/evidence, run:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --start 70 --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR EACR_CITATION EACR_CRITIC_REMOVE EACR_CRITIC_REPAIR EACR_FULL --operating-mode citation+critic --manual --run-id eacr-pilot-dev-10
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id eacr-pilot-dev-10 --manual
```

This historical command created `results/eacr-pilot-dev-10/manifest.json`, `checkpoint.json` and nine completed question traces before the quote-verification failure. Preserve it as a partial result. The later user-authorized recovery completed under `eacr-pilot-dev-10-v2` using the command at the top of this guide. The ASQA smoke ledger was untouched. Changed code/configuration requires a new run ID; do not resume the old run across its source hash. EACR edits are experimental, limited to corroborated single-number corrections or one guarded removal, and have no measured safe-edit accuracy. Inspect edit traces and completeness before drawing conclusions.

For a separate 50-question manual development comparison, use questions 80-129:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --start 80 --count 50 --methods UNCHANGED SCR NCR CECR MEGCR SCCR EACR_CITATION EACR_CRITIC_REMOVE EACR_CRITIC_REPAIR EACR_FULL --operating-mode citation+critic --manual --run-id eacr-development-50
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id eacr-development-50 --manual
```

`--eacr-selector CECR` or `--eacr-selector MEGCR` may be used only in **distinct manually initiated development run IDs**, never as a post-hoc change to a completed manifest. All arms share the same generated answer and selected five-document pool within a run. The report writes pooled three-metric `primary_metrics.csv`/`.json` in `results/<run-id>/` and separate diagnostics. Expect substantially longer runtime than the pilot, up to the configured 6 GB GPU envelope and per-question trace storage. A manual ablation example uses a fresh run ID and the existing `--ablation` switch:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --start 80 --count 50 --methods UNCHANGED SCCR --ablation no_graph --operating-mode citation-only --manual --run-id eacr-dev-no-graph-50
```

The **untouched final** 50-question ASQA cohort is predeclared in `configs/cohorts/final-asqa-50.json` and excludes all source IDs from the first 130 questions. Run it only after manual public-label validation, development comparison, safe-edit review and protocol freeze. The edit arms are runnable but their empirical safety is unvalidated:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --question-ids-file configs\cohorts\final-asqa-50.json --methods UNCHANGED SCR NCR CECR MEGCR SCCR EACR_CITATION EACR_CRITIC_REMOVE EACR_CRITIC_REPAIR EACR_FULL --operating-mode citation+critic --manual --run-id eacr-final-50
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id eacr-final-50 --manual
& .\.venv\Scripts\python.exe -m citerepair.cli statistics --run-id eacr-final-50 --metric citation_f1 --manual
```

Do **not** execute the final command yet: it would consume the held-out cohort before safe editing is validated. An interrupted run resumes by repeating its exact `run` command with `--resume`; the cohort file, configuration and source digest are pinned. The statistics command performs paired question-level bootstrap/sign-flip analysis only after a complete manually initiated benchmark. The dashboard is read-only and displays only Faithfulness, UCR and Citation F1 as primary metrics:

```powershell
& .\.venv\Scripts\python.exe -m streamlit run .\dashboard.py
```

`EACR_CRITIC_REMOVE`, `EACR_CRITIC_REPAIR` and `EACR_FULL` are implemented, manual-only experimental arms. They execute conservative edit gates and may abstain on all claims, as they did in the completed ten-question development pilot. Their safe-edit effectiveness remains unvalidated; do not insert pilot metrics into final paper results.

## Benchmark-v6 recovery and separate experimental critic (manual only)

The immutable `benchmark-v6-50` is **partial, 46/50**. Four failures were diagnosed without rerunning it; see the [benchmark-v6 audit](../research/BENCHMARK_V6_RELIABILITY_AND_CRITIC_AUDIT.md). Execute these commands from the project root in PowerShell. Initialize the dedicated NVIDIA UUID in every new shell and start the project Ollama server separately if it is not already running:

```powershell
& .\scripts\Initialize-Gpu.ps1
& .\scripts\Start-OllamaCuda.ps1
```

In a second initialized PowerShell shell, manually launch a **fresh** 50-question run. It reuses 46 hash-bound answers from v6 and explicitly regenerates the four failed questions; it recomputes all downstream stages. Expect `results/benchmark-v7-50/manifest.json`, `checkpoint.json`, `questions/*.json` and GPU telemetry. The same Qwen3-4B, five-document retrieval and sequential NLI stages require several minutes to hours, up to the available 6 GB VRAM, and enough disk for per-question traces. This is a resource estimate, not a measured v7 runtime.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods UNCHANGED SCR NCR CECR MEGCR SCCR SCCR_CRITIC --operating-mode citation+critic --critic-action remove --manual --run-id benchmark-v7-50 --reuse-answers-from benchmark-v6-50
```

If interrupted, use the **identical** command with `--resume` appended. The manifest pins source/config/model/reuse-log hashes; a changed source or configuration needs another new run ID. The runner verifies completed question-file hashes and retries only incomplete/failed questions. Generate the primary report only after 50/50 complete:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods UNCHANGED SCR NCR CECR MEGCR SCCR SCCR_CRITIC --operating-mode citation+critic --critic-action remove --manual --run-id benchmark-v7-50 --reuse-answers-from benchmark-v6-50 --resume
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id benchmark-v7-50 --manual
```

The report writes pooled Faithfulness, UCR and Citation F1 under `results/benchmark-v7-50/primary-v2/`, alongside separate diagnostics. To inspect the old incomplete run without making a final result, use:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli partial-report --run-id benchmark-v6-50 --manual
```

The **experimental** critic needs development data disjoint from the first 50 ASQA questions. The following manual 20-question development run uses zero-based offset `--start 50`. `--critic-action flag` logs claim-level recovery/risk but removes nothing. It does not alter the original SCCR or `SCCR_CRITIC`. Expect a separate `results/critic-dev-20/` manifest, traces and telemetry; resource use resembles other 20-question GPU runs.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --start 50 --count 20 --methods SCCR SCCR_CRITIC_EXPERIMENTAL --operating-mode citation+critic --critic-action flag --manual --run-id critic-dev-20
& .\.venv\Scripts\python.exe -m citerepair.cli critic-export-dev --run-id critic-dev-20 --output docs\experiments\critic-dev-labels.json --manual
```

Have **two independent reviewers** adjudicate every exported candidate using the question, original claim, evidence pool and answer completeness. Resolve disagreements; set each `safe_to_remove` boolean and `human_adjudicated` to `true`. This human step is mandatory and cannot be auto-filled from benchmark metrics or the independent NLI evaluator. Once complete, fit the threshold and run a **new manually initiated** paired 50-question comparison. Calibration writes `configs/critic-dev-calibration.json` with development IDs, label/checkpoint hashes and zero *observed* development false removals. The evaluation runner rejects any overlap between those development IDs and evaluation IDs. Do not commit private annotation labels unless their use is authorized.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli critic-calibrate --run-id critic-dev-20 --labels docs\experiments\critic-dev-labels.json --output configs\critic-dev-calibration.json --manual
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods UNCHANGED CECR MEGCR SCCR SCCR_CRITIC SCCR_CRITIC_EXPERIMENTAL --operating-mode citation+critic --critic-action remove --critic-calibration configs\critic-dev-calibration.json --manual --run-id critic-heldout-50 --reuse-answers-from benchmark-v7-50
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id critic-heldout-50 --manual
```

If the held-out run is interrupted, repeat **its exact run command** with `--resume` appended. It should reuse all 50 verified v7 answers and recompute critic/evaluation stages. The calibration file digest is pinned in the new manifest; editing it requires another run ID. If adjudicated examples contain no positive or no negative candidate, calibration deliberately fails and removal remains blocked. Inspect supported-claim retention, deletion counts and answer completeness in dashboard diagnostics before interpreting any primary metric change. Launch the read-only dashboard with:

```powershell
& .\.venv\Scripts\streamlit.exe run dashboard.py
```

## SCCR + Critic Removal: paired manual comparison

The user-run `pilot-v5-10` completed 10/10. Its pooled independent-NLI proxies were 50% Faithfulness, 50% UCR, and Citation F1 of 55% unchanged, 56.41% SCR, 60% NCR and 65% CECR/MEGCR/SCCR. The 10-point SCCR difference is a pilot diagnostic; CECR/MEGCR/SCCR are tied. The [stored-evidence audit](../research/PILOT_V5_VERIFIER_AND_CRITIC_AUDIT.md) explains why low NLI entailment cannot safely trigger claim deletion. No new pilot was run during implementation.

From the project directory in PowerShell, initialize CUDA and ensure the dedicated CUDA Ollama server is already running (start it once with `& .\scripts\Start-OllamaCuda.ps1` if needed). Then **manually** launch the paired ten-question comparison:

```powershell
. .\scripts\Initialize-Gpu.ps1
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR SCCR_CRITIC --operating-mode citation+critic --critic-action remove --manual --run-id pilot-v6-critic-paired --reuse-answers-from pilot-v5-10
```

`SCCR` remains citation-only; `SCCR_CRITIC` applies the same SCCR citation decisions plus the conservative removal gate. Other listed methods remain citation-only. The run reuses all ten hash-verified pilot-v5 answers only if the full prompt and retrieval match; extraction, feature verification, critic decisions and independent evaluation are recomputed. The two arms have identical answer/evidence inputs. It writes `results/pilot-v6-critic-paired/manifest.json`, `checkpoint.json`, per-question traces and logs. Runtime and VRAM depend on model loading; allow roughly the prior ten-question GPU run's time and up to the 6 GB device budget. This is an estimate, not measured v6 performance.

To resume interrupted or failed questions with the same source/config identity:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR SCCR_CRITIC --operating-mode citation+critic --critic-action remove --manual --run-id pilot-v6-critic-paired --reuse-answers-from pilot-v5-10 --resume
```

After the checkpoint reports `complete` with 10/10 coverage, generate the pooled three-metric report:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id pilot-v6-critic-paired --manual
& .\.venv\Scripts\python.exe -m streamlit run .\dashboard.py
```

The report writes `primary_metrics.csv`/`.json` and figures under the new run only. Review the stored `critic` verdicts, `critic_removed` IDs, supported-claim-retention diagnostics and answer completeness before interpreting any change in Faithfulness/UCR. Human annotation export remains restricted to completed manually initiated **benchmark** runs; the pilot requires manual trace review and cannot establish removal effectiveness. A zero-removal result is valid and must be reported as such. No setup script or dashboard startup launches this experiment.

## Citation-boundary correction: next manual pilot

The user-run `pilot-v4-10` completed 10/10. Its primary figures are **pooled** claim/citation-count NLI proxies, not question-level macro averages: Original RAG 57.69% Faithfulness, 42.31% UCR, 61.90% Citation F1; SCR 63.41%, NCR 68.29%, CECR 71.43%, MEGCR 73.17%, SCCR 73.17% Citation F1. These are historical pre-correction outputs. Sentence-leading `[3]`/`[4]` citations were attached backward in one question, so the citation improvements must not be interpreted as validated effects. The Virginia answer also exposed malformed citation-conjunction rendering and atomic omission of management departments. Historical files remain unchanged.

From the project directory, after initializing the NVIDIA-only shell and project Ollama server as described below, manually initiate a **new** run. All ten prior answer responses passed read-only hash/provenance reuse validation; the runner verifies each full answer prompt again before using it, then recomputes extraction, repair and evaluation under the corrected source. It will refuse a mismatch rather than regenerate or silently substitute an answer:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR --operating-mode citation-only --manual --run-id pilot-v5-10 --reuse-answers-from pilot-v4-10
```

For interruption or explicit retry of failed questions, use the same identity:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR --operating-mode citation-only --manual --run-id pilot-v5-10 --reuse-answers-from pilot-v4-10 --resume
```

Check `results/pilot-v5-10/checkpoint.json` for `complete` and 10/10 before reporting. Then run:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id pilot-v5-10 --manual
& .\.venv\Scripts\python.exe -m streamlit run .\dashboard.py
```

The report writes three-metric pooled `primary_metrics.csv` and `primary_metrics.json` plus comparison figures under `results/pilot-v5-10/`; diagnostic counts remain separate. The dashboard reads stored reports and runs no benchmark on startup. The new pilot performs local GPU extraction, repair and independent evaluation for ten questions but reuses verified answers; allow roughly the previous pilot's per-question time plus model-loading overhead, with one heavyweight model at a time and up to roughly 6 GB VRAM. These are planning estimates, not measured v5 performance. No corrected pilot is automatically executed.

## Atomic extraction recovery after the partial pilot

`pilot-v3-10` completed 9/10 questions and failed ID `1562758409663917015` because its structured extraction returned repeated parent IDs. The historical checkpoint and question outputs are preserved. Source changes prevent `--resume` on that run. See [the atomic extraction audit](../setup/ATOMIC_EXTRACTION_RELIABILITY_REPORT.md).

To inspect the nine stored questions without implying a complete benchmark, run this from the project directory:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli partial-report --run-id pilot-v3-10 --manual
```

This writes only to `results/pilot-v3-10/partial-inspection/`. `COVERAGE.md` and `primary_metrics.json` show 9/10 and the failed ID. The CSV and figures compare the same nine questions and contain only Faithfulness, Unsupported-Claim Rate and Citation F1. They are independent-NLI proxy diagnostics, not official ALCE or final paper results. The strict `report` command still refuses a partial run.

To manually start a new versioned pilot while reusing all ten hash-verified **answer** responses (including the failed question's completed answer), use:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR --operating-mode citation-only --manual --run-id pilot-v4-10 --reuse-answers-from pilot-v3-10
```

The command recomputes atomic extraction and all downstream methods/evaluation with the current source. Reuse stops if dataset/model/config/method identity or any current full evidence prompt differs from the stored request; it never silently substitutes another answer. Keep the same reuse flag on resume:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods UNCHANGED SCR NCR CECR MEGCR SCCR --operating-mode citation-only --manual --run-id pilot-v4-10 --reuse-answers-from pilot-v3-10 --resume
```

Only after `results/pilot-v4-10/checkpoint.json` says `complete`, generate the completed-run report:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id pilot-v4-10 --manual
```

The dashboard command is unchanged: `& .\.venv\Scripts\python.exe -m streamlit run .\dashboard.py`. A pilot is still a diagnostic run, not a full benchmark. No setup, test or dashboard startup triggers these commands.

## Generation reliability history

The default request is now 4,096 context / 1,536 generated tokens / batch 128. On output truncation or a near-full prompt, one deterministic retry uses 8,192 context / 2,048 generated tokens. Both loads must pass full RTX 4050 placement. This policy is part of the manifest configuration and source hash; see [the investigation](../setup/GENERATION_RELIABILITY_REPORT.md). Qwen3's installed template has emitted thinking despite `think=false` and `/no_think`, so output tokens include any reasoning. Failed answers are not cached. A run can finish `partial` or `failed`; inspect its `checkpoint.json` coverage and failed IDs before reporting. `report` and primary results require `complete`.

The earlier `pilot-v2-10` stopped after three questions. The subsequent user-run `pilot-v3-10` reached nine, then exposed the atomic-ID defect described above. Both manifests are historical and cannot resume after source changes. Use the `pilot-v4-10` command in the preceding section; do not overwrite the prior runs.

All commands below run from the project directory in PowerShell. Use the project environment explicitly; this avoids changing the installed system Python. Never run all examples as a batch. Select the experiment you intend to initiate.

```powershell
Set-Location 'C:\Users\kunal\OneDrive\Desktop\research paper\CiteRepair-RAG'
. .\scripts\Initialize-Gpu.ps1
```

## Setup and validation

Existing software has been reused. For a future setup, use:

```powershell
.\scripts\Setup.ps1 -DownloadData -DownloadModels
.\scripts\Start-OllamaCuda.ps1
& .\.venv\Scripts\python.exe -m citerepair.cli validate
& .\.venv\Scripts\python.exe -m pytest -q
```

The launcher refuses an occupied project port. If the project server is already running on localhost:11435, skip its startup command. The default desktop endpoint 11434 is not approved for this project. Setup installs dependencies/downloads and verifies CUDA; it never launches an experiment. `prepare-models` pins Hugging Face revisions in models/manifest.json. ALCE/RAGTruth downloads are hashed in data/manifest.json.

Ollama downloads are explicit and do not load a model:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:11435/api/pull' -Method Post -ContentType 'application/json' -Body '{"model":"qwen3:4b","stream":false}' -TimeoutSec 1800
Invoke-RestMethod -Uri 'http://127.0.0.1:11435/api/pull' -Method Post -ContentType 'application/json' -Body '{"model":"mistral:7b-instruct-v0.3-q4_K_M","stream":false}' -TimeoutSec 1800
```

## Authorized smoke test

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode smoke --count 1 --methods SCR NCR CECR MEGCR SCCR --operating-mode citation+critic --run-id smoke
```

The default critic flags unsupported claims in a sidecar field; it does not rewrite answer text. The smoke ledger in results/smoke-budget.json persists distinct question IDs across run names and retries and rejects more than ten. An existing run requires `--resume`. Do not delete the ledger to reset the automatic budget. A larger smoke count, up to ten, requires a new run ID if the original run's manifest used a different count; IDs already reserved still count toward the same budget.

## 1. Pilot test (manual only)

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode pilot --count 10 --methods SCR NCR CECR MEGCR SCCR --manual --run-id pilot-10
```

`--manual` is mandatory outside smoke. Pilot is a distinct research run, even at ten questions. It writes results/pilot-10/ and must not be confused with implementation validation.

## 2. Experiments on 50, 100, 300 or all ASQA questions

Each new run automatically includes unchanged original RAG citations as a paired baseline. The manually initiated 10-question pilot above is diagnostic, not a full benchmark.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --manual --run-id asqa-50
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 100 --manual --run-id asqa-100
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 300 --manual --run-id asqa-300
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --all --manual --run-id asqa-all
```

These are alternative commands, not a prescribed automatic sequence. Counts select the first N rows in the pinned ALCE evaluation file, preserving source order. `--all` selects the entire validated file. This deterministic prefix is convenient for operations but can introduce ordering bias; publish the exact manifest IDs and use a preregistered split for research claims. No held-out calibration labels may overlap evaluation IDs.

## 3. Compare methodologies and baselines

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods UNCHANGED SEMANTIC_TOP1 NLI_TOP1 SCR NCR CECR MEGCR SCCR --manual --run-id methods-50
```

Every method receives the same initial answer, retrieved evidence, atomic claims and feature matrices within a run. `UNCHANGED` retains original citations; `SEMANTIC_TOP1` is an ungated nearest-evidence baseline; `NLI_TOP1` restricts NLI selection to one source. These are transparent internal baselines, not claimed reproductions of CiteFix, RARR or official ALCE variants.

The additional `KEYWORD_TOP1`, `KEYWORD_SEMANTIC_INSPIRED`, and `ALCE_POSTHOC_INSPIRED` selectors are available through `--methods`; the latter two are methodological approximations, not exact published reproductions. For example:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods UNCHANGED KEYWORD_TOP1 SEMANTIC_TOP1 KEYWORD_SEMANTIC_INSPIRED ALCE_POSTHOC_INSPIRED NLI_TOP1 SCR NCR CECR MEGCR SCCR --manual --run-id baseline-50
```

Compare retrieval variants in separate runs because they change the draft's evidence context. `--retrieval-mode vanilla` uses sparse retrieval without dense fusion/reranking; the default `hybrid` uses BM25, dense retrieval, RRF and reranking. These are controlled project retrieval configurations, not a published vanilla RAG reproduction.

The remaining comparison selectors are `BERTSCORE_INSPIRED` (local CUDA contextual token alignment), `LLM_SELECT_INSPIRED` (Qwen citation selection with JSON IDs and verified full GPU placement), and `CRITIC_DELETE_INSPIRED` (deletes claims the repair verifier finds unsupported). They require a manual non-smoke run. They are not exact published BERTScore, LLM citation repair, or CriticRAG reproductions; inspect protocol differences before reporting them alongside published results.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods UNCHANGED BERTSCORE_INSPIRED LLM_SELECT_INSPIRED CRITIC_DELETE_INSPIRED --manual --run-id advanced-baselines-50
```

The LLM selector adds one local Qwen request per extracted claim, so reserve materially more time than for purely lexical selectors. All methods in this command still share the original generation and permitted evidence pool. The critic deletion comparator changes answer text by design, so exact text preservation is expected to differ.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --retrieval-mode vanilla --methods UNCHANGED --manual --run-id vanilla-rag-50
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --retrieval-mode hybrid --methods UNCHANGED --manual --run-id hybrid-rag-50
```

## 4. Full SCCR and critic mode

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR --operating-mode citation-only --manual --run-id sccr-only-50
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR --operating-mode citation+critic --manual --run-id sccr-critic-50
```

For a paired comparison on the same answer and evidence, explicitly request `SCCR_CRITIC` alongside citation-only `SCCR` and set removal on the command line:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR SCCR_CRITIC --operating-mode citation+critic --critic-action remove --manual --run-id sccr-paired-50
```

`SCCR_CRITIC` uses the conservative removal gate, while `SCCR` remains citation-only in this paired run. A single-method citation+critic run still supports legacy flag/remove behavior, but it is less useful for paired comparison. Removal is sentence-level and requires explicit corroborated contradiction plus answer-completeness safeguards; this is not a guarantee of truth. Inspect independent supported-claim retention and require human validation before an effectiveness claim. Exact whole-answer text preservation is expected to fall when a claim is removed.

## 5. Ablations and calibration

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR --ablation no_contrastive --manual --run-id ablation-no-contrastive
```

Supported values: `none`, `no_dense`, `no_rerank`, `no_semantic`, `no_contrastive`, `no_nli`, `no_factual_mismatch`, `no_graph`, `no_selective`, `no_atomic`, `no_hallucination`, `evidence_contrast_only`, `claim_perturbation_only`. Run one intentional command per ablation. The graph ablation selects an independently best edge per atom and can reduce coverage of compound sentences. Contrast-only variants use the same fixed thresholds and do not tune them automatically.

SCCR-Lite and SCCR-Full are separately selectable method names. SCCR is the full default. A manual benchmark may compare them on identical generated drafts:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR_LITE SCCR_FULL --manual --run-id sccr-variants-50
```

## Blinded human annotation (manual only)

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli annotate-export --run-id asqa-50 --reviewers 2 --manual
& .\.venv\Scripts\python.exe -m citerepair.cli annotate-agreement --reviewer-1 .\results\asqa-50\human-annotation\reviewer-1.csv --reviewer-2 .\results\asqa-50\human-annotation\reviewer-2.csv --output .\results\asqa-50\human-annotation\agreement.json --manual
```

Export requires a completed manually initiated benchmark. It creates blinded reviewer CSV/XLSX files and a private method key outside the reviewer folder. Human reviewers fill labels independently before the second command; it computes paired Cohen kappa and an adjudication queue. See [annotation guidelines](./HUMAN_ANNOTATION_GUIDELINES.md). For 50 questions, review time depends on the number of claims and methods; no human labels are generated by setup or tests.

After an adjudicated CSV has been prepared, compute empirical risk versus accepted-repair coverage:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli risk-coverage --adjudicated .\results\asqa-50\human-annotation\adjudicated.csv --private-key .\results\asqa-50\human-annotation-private-key.json --output .\results\asqa-50\human-annotation\risk-coverage.json --manual
```

The output records labeled attempted repairs per method and risk-coverage points; pending and uncertain labels are excluded. It does not infer effectiveness from unlabeled examples.
When points exist, it also writes PNG, SVG and PDF risk-coverage and calibration curves next to the JSON. Agreement writes field-level confusion matrices in the same three formats. These graphs require real human labels and remain absent until manual annotation.

## Official ALCE score adapter (manual only)

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli alce-export --run-id asqa-50 --manual
& .\.venv\Scripts\python.exe -m citerepair.cli alce-str-em --input .\results\asqa-50\official-alce\SCCR.json --alce-repo .\third_party\ALCE --manual
```

The export writes one ALCE-format JSON per method, retaining the exact generated output and displayed evidence order. The second command requires an inspected checkout of the [official ALCE evaluator](https://github.com/princeton-nlp/ALCE/blob/main/eval.py) and its dependencies in a compatible environment. It invokes only ALCE's length and STR-EM path (`--no_rouge`); the resulting `.score` and `.str-em.json` files **do not contain official citation AutoAIS**. The official AutoAIS model must not silently CPU-offload on this 6 GB GPU. Full placement and compatibility remain a documented blocker; independent NLI proxy scores in `independent-evaluation-v2.json` are not official ALCE scores. No ALCE evaluation is launched by this guide or startup code.

Calibrate only on human-labeled held-out examples:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli calibrate --input .\data\calibration-labels.json --output .\configs\calibration.json --manual
```

Input object: `split: "calibration"`, `annotation_protocol`, `evaluation_question_ids`, and `examples` containing `question_id`, raw `score` and binary `repair_correct`. At least twenty labels with both outcomes are required as a minimum software guard, not a claim of statistical adequacy. Set `calibration` in a copied run configuration to the output path. Overlap with evaluation IDs is rejected. Default SCCR is uncalibrated until this step is completed. Fine-tuning is not performed.

## 6. Secondary LLM and secondary datasets

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --secondary --methods SCCR --manual --run-id mistral-50
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --dataset eli5 --count 50 --methods SCCR --manual --run-id eli5-50
& .\.venv\Scripts\python.exe -m citerepair.cli ragtruth --count 50 --manual
```

Mistral-7B uses the configured Q4 tag; 6 GB fit is checked before text inference. If full GPU placement fails even after lower context/batch, execution stops. No CPU fallback is performed. RAGTruth writes results/ragtruth/predictions.json with sentence-span overlap labels; it does not claim official word-level benchmark scores.

After an explicitly manual RAGTruth prediction run, score its stored outputs against the pinned test labels without launching another model:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli ragtruth-score --predictions .\results\ragtruth\predictions.json --output .\results\ragtruth\case-scores.json --manual
```

The case-level precision/recall/F1 formula follows [RAGTruth's official baseline scoring code](https://github.com/ParticleMedia/RAGTruth/blob/main/baseline/predict_and_evaluate.py); the output records the evaluated subset size and whether it covers the full test split. Character- and word-overlap scores are separate project proxies because the current detector predicts sentence spans, and their aggregation need not match every published span metric. This command performs no inference.

## 7. Independent evaluation

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli evaluate --run-id methods-50 --manual
```

Writes independent-evaluation-v2.json under the run directory without replacing historical results. Uses the run's pinned independent NLI model and title-aware selected evidence. This is an automatic claim proxy, not human adjudication. Undefined denominators are JSON null; they are not replaced by perfect scores.

## 8. Resume an interrupted run

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode smoke --count 1 --methods SCR NCR CECR MEGCR SCCR --operating-mode citation+critic --run-id smoke --resume
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 100 --manual --run-id asqa-100 --resume
```

Match the original command's configuration, dataset, count, methods, mode and model. Source/model/data/configuration hashes must match. Completed question files are verified by checksum and skipped; cached model outputs avoid repeated calls. Ctrl+C records interruption through the runner's cleanup path. Sudden power loss can leave a temporary file, but committed JSON uses atomic replacement. A checkpoint marks a question complete only after its result file is durable at the application level; no claim of hardware-level fsync durability is made.

## 9. Tables and graphs

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli report --run-id methods-50 --manual
```

Produces primary_metrics.csv and primary_metrics.json with exactly method, faithfulness, unsupported_claim_rate and citation_f1 as the primary columns. The primary rates pool integer claim/citation denominators. The faithfulness_comparison, ucr_comparison, citation_f1_comparison and combined_metrics_comparison figures each have PNG, SVG and PDF versions. Detailed comparison.csv, comparison.json, question traces and diagnostics remain separate. The primary JSON records evaluator revision, version, thresholds, definitions and denominators. These are independent NLI proxies, not official ALCE Citation F1. Smoke figures remain diagnostic.

The report also creates supplementary PNG/SVG/PDF plots for quality components, selection latency, decision categories and before/after claim counts. It writes efficiency.json with mean, median, P90 and P95 question latency. These summaries do not infer cold/warm cache state. Gold-based retrieval metrics appear only with verified relevance IDs. Run question-level paired inference only after completing a manual benchmark:

For an existing historical smoke run, the corrected evaluator and selectors can be replayed over stored draft/evidence without using another ASQA ID:

    & .\.venv\Scripts\python.exe scripts\reevaluate_stored.py --run-id smoke-contrastive-final --replay
    & .\.venv\Scripts\python.exe scripts\export_primary.py --run-id smoke-contrastive-final

This writes versioned primary-replay-v2.json and primary-v2/ files. Original question JSON and historical scores remain intact. A repeated replay requires a new versioned destination so incompatible outputs cannot be overwritten silently.

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli statistics --run-id methods-50 --metric citation_f1 --draws 2000 --manual
```

This writes `paired-citation_f1.json` with paired bootstrap 95% intervals, sign-flip randomization p-values, paired effect sizes and Holm correction. The unit of resampling is the question, not the claim. This remains analysis of stored automatic proxy scores unless a separately labeled human or official metric input is provided; the command refuses smoke and pilot runs.

## 10. Update the paper with actual results

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli update-paper --run-id methods-50 --manual
```

Replaces paper/results.tex with an actual measured table from a completed benchmark. It refuses smoke/pilot research-result insertion. Review the table, metric definitions, limitations and provenance before making claims in paper/main.tex. Compile manually with an IEEEtran-capable TeX installation:

```powershell
Push-Location .\paper
latexmk -pdf main.tex
Pop-Location
```

## Controlled citation corruption

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli corrupt --input .\data\verified-claims.json --output .\data\controlled-corruption.json --manual
```

Each input example requires `answer`, `docs` with numeric IDs, `verified_supported: true`, and `gold_citations`. Produces citation swaps, deletions and invalid-reference variants while preserving non-citation text. Gold labels must be manually verified. Do not label a high embedding score as verified support.

## GPU measurements and dashboard

```powershell
.\scripts\Monitor-Gpu.ps1 -IntervalSeconds 2
.\scripts\Benchmark-Gpu.ps1 -Manual
& .\.venv\Scripts\python.exe -m streamlit run .\dashboard.py
```

Monitoring is read-only. The benchmark is an explicitly manual synthetic context/batch sweep and writes results/gpu-benchmark/measurements.json and telemetry.csv; it changes no default configuration. Distinguish requested from actual fallback context/batch and discard incomparable/truncated outputs. Dashboard startup launches no inference. Its one-question demo requires first enabling the manual-demo checkbox and then clicking a separate run button; it uses a selected ALCE example evidence pool and writes under results/manual-demo, outside benchmark summaries. Use the CLI for the authoritative capped smoke or manual research runner.

## Output schema and resource requirements

Each run contains manifest.json (source/model/data/configuration identity), checkpoint.json (completion/failure state), questions/*.json (original/final answers, atoms, evidence, edge probabilities, decisions, metric denominators and inference timing), and timestamped telemetry CSV. Cached intermediate outputs live under cache/. Logs are under logs/.

Budget one GPU model at a time, 6 GB VRAM and 16 GB RAM. Qwen3-4B's downloaded weights are approximately 2.5 GB; runtime allocation includes KV cache and buffers. The ALCE archive is 451,297,280 bytes; extracted data, cached HF models and both LLMs require several additional GB. Leave at least 15 GB free as a planning allowance, not a measured total. Full runs grow JSON/cache storage with question/claim count.

Wall-time estimates must be based on the actual GPU report and a manually run pilot. A one-question smoke time cannot establish sustained full-run throughput. Rough operational planning may multiply measured per-question time by count, but label that a planning estimate, never a research result; cache state, document lengths, model switching and thermal behavior change costs substantially. No precise 50/100/300-question time has been measured automatically.
