# CiteRepair-RAG

Selective Contrastive Citation Repair (SCCR): distinguish unsupported claims from supported claims with incorrect citations, preserving original non-citation text.

This repository implements SCR, NCR, CECR, MEGCR and SCCR, hybrid candidate retrieval, local Qwen3-4B generation, atomic claim analysis, independent NLI evaluation, cached results, resumable experiments and a read-only Streamlit dashboard. Research results and calibrated superiority claims remain pending manual experiments.

## Start here

```powershell
Set-Location 'C:\Users\kunal\OneDrive\Desktop\research paper\CiteRepair-RAG'
. .\scripts\Initialize-Gpu.ps1
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m citerepair.cli validate
```

Use [the execution guide](docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md) for model downloads, the capped smoke test, manual experiments, resumption, reporting and dashboard commands. [Project status](PROJECT_STATUS.md) records actual verification and remaining limitations. [The persisted specification](docs/research/MASTER_RESEARCH_SPECIFICATION.md) records requirements and provenance.

## Research boundaries

- CUDA RTX 4050 only. No CPU model fallback or paid APIs.
- Automatic research budget: at most ten distinct ASQA questions, persisted across runs.
- All larger runs, secondary-model runs, ablations, calibration and tuning require explicit manual commands.
- ALCE's supplied top-100 candidates are reranked; this is not a full Wikipedia retrieval reproduction.
- Automatic citation metrics use an independent NLI proxy, not the official ALCE AutoAIS evaluator. Do not directly rank these results against published scores.
- Default SCCR thresholds are uncalibrated. A held-out human-labeled calibration workflow is provided; no fine-tuning is performed.
- Text preservation means exact equality after removing numeric citation tokens. Unsupported flags are sidecar annotations; critic removal intentionally changes text.
- No experiment starts from imports, setup, tests, or dashboard startup.
