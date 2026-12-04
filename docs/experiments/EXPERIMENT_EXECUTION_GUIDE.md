# Manual experiment execution guide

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

## 4. Full SCCR and critic mode

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR --operating-mode citation-only --manual --run-id sccr-only-50
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR --operating-mode citation+critic --manual --run-id sccr-critic-50
```

To remove rather than flag unsupported sentences, copy configs/default.json to configs/critic-remove.json and set `critic_action` to `remove`:

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli --config .\configs\critic-remove.json run --mode benchmark --count 50 --methods SCCR --operating-mode citation+critic --manual --run-id sccr-remove-50
```

Removal is sentence-level and conservative about implementation semantics, not a guarantee that NLI judgments are correct. A mixed supported/unsupported sentence can be removed as a whole; inspect supported-claim retention. Exact whole-answer text preservation is expected to fall in removal mode.

## 5. Ablations and calibration

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli run --mode benchmark --count 50 --methods SCCR --ablation no_contrastive --manual --run-id ablation-no-contrastive
```

Supported values: `no_dense`, `no_rerank`, `no_semantic`, `no_contrastive`, `no_graph`, `no_selective`. Run one intentional command per ablation. Baseline is `none`. The graph ablation restricts selection to one highest-entailment edge and can reduce coverage of compound sentences.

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

## 7. Independent evaluation

```powershell
& .\.venv\Scripts\python.exe -m citerepair.cli evaluate --run-id methods-50 --manual
```

Writes independent-evaluation.json under the run directory. Uses the independent NLI model in configuration and stored original evidence/claims. This is an automatic proxy, not human adjudication. The initial run also stores independently evaluated metrics. Undefined denominators are JSON null; they are not replaced by perfect scores.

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

Produces comparison.csv, comparison.json and citation-f1.png. Tables report macro means and the number of defined observations per metric. They are descriptive; statistical significance, confidence intervals and multiple-comparison adjustment require a separately specified analysis. Smoke plots remain labeled smoke and do not establish method superiority.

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

Monitoring is read-only. The benchmark is an explicitly manual synthetic context/batch sweep and writes results/gpu-benchmark/measurements.json and telemetry.csv; it changes no default configuration. Distinguish requested from actual fallback context/batch and discard incomparable/truncated outputs. Dashboard startup and all controls read stored files only.

## Output schema and resource requirements

Each run contains manifest.json (source/model/data/configuration identity), checkpoint.json (completion/failure state), questions/*.json (original/final answers, atoms, evidence, edge probabilities, decisions, metric denominators and inference timing), and timestamped telemetry CSV. Cached intermediate outputs live under cache/. Logs are under logs/.

Budget one GPU model at a time, 6 GB VRAM and 16 GB RAM. Qwen3-4B's downloaded weights are approximately 2.5 GB; runtime allocation includes KV cache and buffers. The ALCE archive is 451,297,280 bytes; extracted data, cached HF models and both LLMs require several additional GB. Leave at least 15 GB free as a planning allowance, not a measured total. Full runs grow JSON/cache storage with question/claim count.

Wall-time estimates must be based on the actual GPU report and a manually run pilot. A one-question smoke time cannot establish sustained full-run throughput. Rough operational planning may multiply measured per-question time by count, but label that a planning estimate, never a research result; cache state, document lengths, model switching and thermal behavior change costs substantially. No precise 50/100/300-question time has been measured automatically.
