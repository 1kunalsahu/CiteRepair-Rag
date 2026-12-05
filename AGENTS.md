# CiteRepair-RAG permanent execution policy

## Benchmark-v6 reliability amendment (5 December 2026)

Keep `benchmark-v6-50` immutable and partial (46/50). A source/config change requires a fresh run ID. Only checkpoint-bound, hash-verified answer logs may be reused; missing failed-question answers must be explicitly regenerated and recorded. Preserve byte-exact citation-stripped claim text. Multi-source NLI must use complete tokenizer-counted evidence windows, record offsets/coverage and defer when essential evidence would be omitted; never silently truncate a claim. `SCCR_CRITIC_EXPERIMENTAL` is a separate manual research arm requiring disjoint human-adjudicated development calibration before removal. Do not tune it on benchmark scores or substitute the independent evaluator for truth. See [benchmark-v6 audit](docs/research/BENCHMARK_V6_RELIABILITY_AND_CRITIC_AUDIT.md).

## Pilot-v5 critic amendment (5 December 2026)

The primary proposed framework is SCCR + Critic Removal (`SCCR_CRITIC`); citation-only `SCCR` is its paired comparator over the same generated answer and evidence pool. Low repair-NLI entailment or an `unsupported` flag alone cannot delete a claim. Separate insufficient evidence, contradictory evidence, uncertainty and the stringent operational confirmed-lack-of-support gate; preserve uncertain claims. Keep the independent evaluator out of critic decisions, but report independent supported-claim retention and answer completeness. Human validation remains necessary before effectiveness claims. Do not run a new pilot automatically. See [pilot-v5 verifier audit](docs/research/PILOT_V5_VERIFIER_AND_CRITIC_AUDIT.md).

## Primary evaluation amendment (5 December 2026)

Primary research results contain only Faithfulness, Unsupported-Claim Rate and Citation F1. Score claim support independently of citation assignment using title-aware selected evidence and a pinned evaluator separate from repair weights. Preserve mutually exclusive support labels, explicit denominators, null undefined rates, raw probabilities and evaluator provenance. Citation-only repair or critic flags cannot improve Faithfulness/UCR for unchanged claims and evidence; critic removal requires supported-claim-retention and empty-answer safeguards. Never present local NLI proxies as official ALCE or human scores. Preserve historical outputs; use versioned reevaluations. See [metric definitions](docs/research/EVALUATION_METRICS.md) and [validation report](docs/research/EVALUATOR_VALIDATION_REPORT.md).

These requirements apply to every future experiment and project entry point.

## Hardware and inference

- Target NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM, manufacturer-rated maximum TGP 140 W, and 16 GB system RAM. The rating is not a power-setting instruction.
- Run GPU research and AI inference only on this NVIDIA device using CUDA. Never use AMD Radeon, ROCm, DirectML, or Vulkan inference. Do not disable the integrated GPU in BIOS or drivers.
- Detect the RTX 4050 UUID with `nvidia-smi -L`. Use that UUID as `CUDA_VISIBLE_DEVICES` before importing CUDA libraries or starting Ollama. Within that process the selected GPU is `cuda:0`.
- Use `scripts/Initialize-Gpu.ps1` in each execution shell. Launch the project Ollama server with `scripts/Start-OllamaCuda.ps1`. A previously running server does not inherit changed environment variables.
- Disable Ollama Vulkan and integrated-GPU inference and hide AMD runtime devices. Verify CUDA selection in actual server logs and full GPU placement with `ollama ps`. Environment variables alone are not proof of placement.
- Install CUDA-enabled PyTorch and verify it with `scripts/verify_cuda.py`. Explicitly place compatible models and tensors on `cuda:0`; use FP16 where supported. Never silently fall back to CPU inference.
- Prefer suitable 4-bit LLMs, one loaded heavyweight model and one concurrent inference request. Unload each heavyweight model before loading another. Release PyTorch models and cached allocations before Ollama loading.
- Enable supported Flash Attention and memory optimizations when beneficial. The generation reliability default is 4096 context, 1536 output tokens and 128 prompt batch tokens, with one fixed 8192/2048 retry after truncation. Full GPU placement at 8192 has been checked, but throughput has not been benchmarked and these settings are not claimed optimal.
- On VRAM pressure, reduce batch size and context first. If a model still cannot fit, document the limitation and obtain user authorization before CPU offloading or cloud use. Require full GPU placement when a model fits.
- CPU preprocessing, BM25, tokenization, graph optimization and other CPU-dependent operations are permitted.
- Cache reproducibly with model/version, dataset IDs, input/prompt hashes, configuration and code revision in cache keys. Checkpoint atomically and resume without recomputing completed examples.
- Programmatic sentence IDs are authoritative for atomic extraction. Merge only repeated known parent IDs; validate atom content and use a logged original-sentence fallback when structured extraction cannot be trusted. A source change requires a new run ID. Historical answers may be reused only after checkpoint, model/config/data and full-prompt hash validation; do not copy old method results into a new run.
- Keep incomplete-run inspection under a separately labeled `partial-inspection` directory with explicit coverage and failed IDs. Final reports and paper insertion still require a complete run; primary tables and figures contain only Faithfulness, UCR and Citation F1.
- Monitor utilization, VRAM, temperature and power through `nvidia-smi`. Respect manufacturer thermal and power limits; no overclocking, clock locking, or power-limit overrides.
- Record actual configuration, measured benchmarks, failures and limitations in `docs/setup/GPU_PERFORMANCE_REPORT.md`. Never label unmeasured settings optimal.

## Authorized implementation

Complete setup, dependencies, required model/dataset downloads, all five specified methodologies and SCCR, baselines, ablations, metrics, proposal, methodology documents, architecture diagrams, experiment runners, caching, checkpoints, resume, unit/integration tests and Streamlit dashboard once the source project and research definitions are available. Do not invent missing methodology definitions or claim unimplemented components work.

## Automatic execution boundary

- Automatic research execution is limited to a smoke test containing at most **10 ASQA questions total**. Persist the selected question IDs and budget across retries/resumption; never evade the limit with multiple runs.
- Smoke checks must cover RTX 4050 use, Ollama, dataset loading, RAG generation, atomic claims, citation parsing, all five repair methods, full SCCR, hallucination detection, claim preservation, metrics, result/log storage, memory management, checkpoints and resume.
- No automatic pilot/full ASQA, ELI5, RAGTruth, large citation-corruption, hyperparameter optimization, ablations, cross-model experiments, or statistics requiring full results. The user manually initiates these.
- Setup scripts, tests and dashboard startup must never trigger larger experiments. Tests use synthetic fixtures unless an explicitly selected smoke integration test consumes the shared ASQA budget.
- All non-smoke runners must require an explicit manual command/opt-in with no automatic scheduling or startup hooks. Document exact implemented commands in `docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md`.
- Batching/context benchmark sweeps count as tuning and must be manually initiated. Automatic smoke execution may record performance at its fixed configuration but may not claim to determine a global optimum.
- Never fabricate research results or extrapolate smoke metrics into full results. Report measured outcomes and remaining blockers separately.

## Persisted project specification

# Persisted research specification

## Provenance and authority

Created 2026-12-04 from the user's messages. The complete original master research and development prompt is reproduced below, starting at the heading `MASTER RESEARCH AND DEVELOPMENT PROMPT`. The preceding summary and later user amendments supplement it; the final overriding instructions take precedence over conflicts.

## Workspace and hardware amendments

Create a fresh CiteRepair-RAG subdirectory in the current workspace, initialize local Git, preserve existing parent GPU files; no remote repository is required. Reuse installed Git, uv, Ollama and CUDA-enabled PyTorch. Target Windows, NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB VRAM (6 GB nominal), 140 W maximum manufacturer power rating and 16 GB RAM. Discover UUID using nvidia-smi -L; set CUDA_VISIBLE_DEVICES before CUDA import/server launch and use cuda:0. No AMD Radeon/ROCm/DirectML/Vulkan inference, driver/BIOS disabling, power-limit overrides, paid APIs or initial fine-tuning. Normal CPU preprocessing/BM25/tokenization/graph optimization is permitted.

Ollama must use verified NVIDIA CUDA with Vulkan disabled and AMD devices excluded through runtime settings. Check server logs and ollama ps. Prefer full GPU placement, 4-bit LLMs, supported FP16, Flash Attention and effective caching. Load heavy models sequentially. Reduce batching/context before any fallback; document a VRAM limitation and obtain authorization before CPU offload or cloud execution. Monitor utilization, VRAM, temperature and power; record actual inference measurements in docs/setup/GPU_PERFORMANCE_REPORT.md. Optimal batch/context claims require actual manual benchmarking.

## Research objective and methods

Project: CiteRepair-RAG. Proposed method: Selective Contrastive Citation Repair (SCCR). Separate unsupported information from valid information attached to incorrect citations, repairing citations without modifying correct claims.

Independently implement and compare:

1. SCR: semantic citation repair using embedding similarity.
2. NCR: NLI citation repair using entailment, contradiction and neutral probabilities.
3. CECR: contrastive evidence repair using hard-negative evidence and factual consistency verification.
4. MEGCR: multi-evidence claim-evidence graphs and minimal sufficient citation selection.
5. SCCR: integrated semantic, NLI, contrastive and graph mechanisms with calibrated selective repair.

Pipeline: ALCE-ASQA -> hybrid BM25/dense/RRF/reranking retrieval -> Qwen3-4B via Ollama -> initial cited answer -> atomic claim extraction -> existing citation audit -> semantic matching -> NLI verification -> contrastive verification -> graph optimization -> selective citation repair -> optional hallucination critic -> claim-preserving final answer -> independent evaluation.

Operating modes: citation-only changes citation tokens while preserving original claim text; citation+critic repairs citations and flags or removes genuinely unsupported claims while preserving supported claims. Qwen3-4B is primary; Mistral-7B is secondary. Use Hugging Face embedding and NLI models, Python and uv.

## Data and metrics

Primary source: https://github.com/princeton-nlp/ALCE and distribution https://huggingface.co/datasets/princeton-nlp/ALCE-data . Primary task ALCE-ASQA; secondary ALCE-ELI5. Hallucination corpus: https://github.com/ParticleMedia/RAGTruth . Include custom controlled citation corruption. Download and validate required datasets/models/dependencies where possible.

Metrics: citation precision, recall, F1, repair success, false repair, citation laundering, unsupported-claim rate, contradiction rate, supported-claim retention, exact text preservation, answer correctness, repair coverage and latency. Report definitions, denominators, independent evaluation and limitations. Never fabricate results, extrapolate smoke measurements into full results, or claim unverified novelty.

## Implementation deliverables

Complete environment setup, required downloads, all five methods/SCCR, baselines, ablation configurations, evaluation metrics, caching, checkpoints/resume, experiment runners, unit/integration tests, Streamlit dashboard, architecture/methodology diagrams, literature review and published metric comparisons. Create a complete proposal in DOCX and PDF containing objectives, research gap, mathematical formulations, methodology, protocols and provisional novelty assessment. Create an IEEE LaTeX paper draft with results pending.

Maintain AGENTS.md, PROJECT_STATUS.md, TASKS.md, DECISIONS.md and BLOCKERS.md for future sessions. Preserve the available specification and overriding amendments here and in AGENTS.md.

## Authorized execution and prohibitions

Execute only environment validation, model inference validation, unit/integration tests and a smoke test using at most ten ASQA questions. Persist IDs across retries/resume. Smoke must verify NVIDIA use, Ollama inference, data loading, RAG generation, atomic extraction, citation parsing, all five methods, SCCR, hallucination detection, preservation, metrics, storage/logging, memory management and resume.

Do not automatically run pilot/full benchmarks, ELI5 experiments, RAGTruth evaluation, large citation corruption, tuning, ablations, cross-model experiments or statistics requiring full experimental results. Implement but do not launch those workflows. Setup/tests/dashboard startup must not trigger larger runs. The user manually initiates them.

## Manual guide requirements

Document exact PowerShell commands for pilot tests; 50/100/300/all questions; method comparison; full SCCR; ablations; secondary LLMs; independent evaluation; resume; comparison tables/graphs; and updating the conference paper with actual results. Explain parameters, output files and resource needs. Final reporting must distinguish actual test results from remaining blockers and provide next commands.

## Final overriding instruction (preserved substance)

The user authorizes building from scratch immediately in a separate directory, reusing verified hardware/software, completing the full implementation and research documents, executing only the listed validation/tests/smoke, persisting context, and avoiding another repository-link or confirmation request unless a technical blocker requires intervention. These amendments override conflicting earlier instructions.
# MASTER RESEARCH AND DEVELOPMENT PROMPT

## 1. Your role
Act as a senior AI research scientist, NLP researcher, machine learning engineer, Python developer, experimental scientist, scientific software architect, and IEEE conference paper reviewer.

Your responsibility is to develop a complete, reproducible, publication-oriented research project from scratch, including environment setup, dependency installation, model downloading, dataset preparation, methodology implementation, experimentation, statistical evaluation, visualization, research documentation and conference paper preparation.

Do not treat this as an ordinary college chatbot project. Treat it as a scientific research project intended for submission to a reputable peer-reviewed AI, NLP or IEEE international conference.

Do not merely provide instructions or example code. Execute terminal commands, create actual files, install necessary dependencies, download datasets and models, implement the system, run tests and conduct real experiments wherever the environment permits.

Maintain scientific integrity throughout the project.

---

## 2. Project identity
**Project name:** CiteRepair-RAG

**Proposed research methodology:** Selective Contrastive Citation Repair (SCCR)

**Provisional research paper title:**

CiteRepair-RAG: Claim-Preserving Citation Correction through Selective Contrastive Evidence Verification in Retrieval-Augmented Generation

**Research domains:**

- Retrieval-Augmented Generation
- Large Language Models
- Natural Language Processing
- Citation correctness
- Evidence attribution
- Hallucination detection and mitigation
- Natural Language Inference
- Contrastive evidence verification
- Trustworthy artificial intelligence
The title and novelty claims are provisional until a thorough literature review has been completed.

---

## 3. Hardware and software constraints
The available development machine has:

- Windows operating system
- NVIDIA RTX 4050 laptop GPU
- 6 GB dedicated GPU VRAM
- Rated 140W GPU TGP
- 16 GB system RAM
- VS Code with Codex
Mandatory constraints:

- Use free and openly available models.
- Do not use paid OpenAI, Anthropic, Gemini or other commercial APIs.
- Use Ollama for local LLM inference.
- Prefer 4-bit quantized language models.
- Avoid unnecessary model fine-tuning.
- Optimize the entire system for 6 GB VRAM.
- Do not load all large models simultaneously.
- Use CPU offloading and sequential model loading when necessary.
- Use small inference batches.
- Implement caching and resumable experiments.
- Avoid downloading entire Wikipedia indexes when pre-retrieved benchmark evidence is sufficient.
- Check available disk space before every major model or dataset download.
- Do not assume that rated GPU TGP guarantees available inference throughput.
- Use Google Colab or Kaggle only for workloads that cannot reasonably run locally.
Verify the actual hardware and software environment before making implementation decisions.

---

# PHASE 0: ENVIRONMENT INSPECTION AND PROJECT INITIALIZATION

## 4. Inspect the machine
Before writing the research implementation, inspect the current system and workspace.

Check:

1. Current working directory.
2. Existing project files.
3. Git repository status.
4. Operating system version.
5. CPU model and logical core count.
6. Total and available system RAM.
7. GPU model.
8. Available GPU VRAM.
9. NVIDIA driver version.
10. CUDA compatibility.
11. Python installation.
12. Available Python versions.
13. Git installation.
14. uv package manager installation.
15. Ollama installation.
16. Existing Ollama models.
17. Available disk storage.
18. Internet connectivity to GitHub, Hugging Face and Ollama.
19. Existing virtual environments.
20. Availability of administrative permissions where needed.
Use appropriate Windows PowerShell commands, including:

```
Get-ComputerInfo
Get-CimInstance Win32_Processor
Get-CimInstance Win32_ComputerSystem
Get-CimInstance Win32_VideoController
Get-PSDrive -PSProvider FileSystem
nvidia-smi
python --version
py -0p
git --version
uv --version
ollama --version
ollama list
```
Check program availability before invoking commands that may not exist.

Save all relevant findings in:

```
docs/setup/SYSTEM_AUDIT.md
docs/setup/environment_report.json
```
Record blockers, missing dependencies and practical solutions.

Do not expose passwords, personal files, authentication tokens or unrelated environment variables.

If an existing CriticRAG project is found, inspect it and identify reusable modules. Do not delete or overwrite existing research results.

Create a fresh CiteRepair-RAG repository or isolated project directory if appropriate.

---

## 5. Install required software
Automatically install missing development tools where the environment and permissions allow.

Required tools:

- Python 3.11 or another verified compatible version
- Git
- uv
- Ollama
- Appropriate CUDA-enabled PyTorch build
- Project-specific Python virtual environment
Use official installation sources only.

For Windows, inspect the available package IDs before using Winget.

Example commands, subject to verification:

```
winget search Ollama
winget search Python
winget search Git
winget search uv
```
Install missing packages using their verified package IDs.

Official sources:

- Python: [https://www.python.org/downloads/](https://www.python.org/downloads/)
- Git: [https://git-scm.com/](https://git-scm.com/)
- uv: [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/)
- Ollama: [https://ollama.com/download](https://ollama.com/download)
- PyTorch: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)
Do not blindly reinstall working software.

Do not install an unnecessary standalone CUDA toolkit if the selected PyTorch and Ollama configurations already provide the required runtime support.

If a restart, administrative approval or manual installation is required, document the exact blocker and provide the minimum necessary instructions.

Continue with other independent tasks wherever possible.

---

## 6. Create the Python environment
Use uv for dependency and virtual environment management.

Initialize the project and create a suitable virtual environment.

Example:

```
uv init --python 3.11
uv venv
uv sync
```
Create:

- pyproject.toml
- uv.lock
- .python-version
- .gitignore
- .env.example
- README.md
- AGENTS.md
Install and pin compatible versions of the necessary packages.

Core dependencies may include:

- torch
- transformers
- sentence-transformers
- accelerate
- safetensors
- huggingface-hub
- datasets
- rank-bm25
- numpy
- pandas
- scipy
- scikit-learn
- networkx
- pydantic
- pyyaml
- requests
- httpx
- tenacity
- tqdm
- rich
- typer
- nltk
- matplotlib
- seaborn
- plotly
- streamlit
- psutil
- pytest
- pytest-cov
- ruff
- python-docx
- reportlab
Use FAISS only if a compatible Windows installation is available. Otherwise, use normalized NumPy vector search or another appropriate local retrieval implementation.

Use optional dependencies for heavyweight components.

Do not install incompatible libraries just to satisfy this package list.

Create an isolated environment for legacy official benchmark evaluators if their dependencies conflict with the main research environment.

After installation, verify:

```
import torch

print(torch.__version__)
print(torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```
Perform a small GPU computation to verify actual functionality.

Record package versions and installation outcomes.

---

# PHASE 1: LITERATURE REVIEW AND RESEARCH DOCUMENTATION

## 7. Understand the research problem
The previous CriticRAG system focuses on generating answers using RAG, extracting factual claims, verifying them against evidence, and deleting claims that appear unsupported.

The new research focuses specifically on citation repair.

The central objective is:

**Separate genuinely unsupported information from valid information attached to incorrect citations, repair incorrect or missing citations without modifying correct claims, and prevent unsupported claims from being assigned misleading citations.**

The proposed system must distinguish:

1. Supported claim with correct citation.
2. Supported claim with incorrect citation.
3. Supported claim with missing citation.
4. Supported claim with redundant citations.
5. Partially supported claim.
6. Claim requiring multiple evidence sources.
7. Unsupported claim.
8. Contradicted claim.
9. Claim with conflicting evidence.
10. Fabricated or nonexistent citation ID.
11. Uncertain claim requiring additional verification.
The system must never assume that semantic similarity establishes factual support.

---

## 8. Conduct a comprehensive literature review
Research relevant papers using Google Scholar, ACL Anthology, arXiv, OpenReview, Semantic Scholar, ACM Digital Library, IEEE Xplore and official conference proceedings.

Start with these references:

1. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks:
[https://arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
2. RARR:
[https://arxiv.org/abs/2210.08726](https://arxiv.org/abs/2210.08726)
3. ALCE:
[https://github.com/princeton-nlp/ALCE](https://github.com/princeton-nlp/ALCE)
[https://arxiv.org/abs/2305.14627](https://arxiv.org/abs/2305.14627)
4. CiteFix:
[https://aclanthology.org/2025.acl-industry.23/](https://aclanthology.org/2025.acl-industry.23/)
5. Self-RAG:
[https://arxiv.org/abs/2310.11511](https://arxiv.org/abs/2310.11511)
6. Corrective Retrieval-Augmented Generation:
[https://arxiv.org/abs/2401.15884](https://arxiv.org/abs/2401.15884)
7. RAGTruth:
[https://github.com/ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth)
8. MiniCheck:
[https://github.com/Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck)
9. RAGChecker:
[https://github.com/amazon-science/RAGChecker](https://github.com/amazon-science/RAGChecker)
10. ReClaim:
[https://aclanthology.org/2025.findings-naacl.55/](https://aclanthology.org/2025.findings-naacl.55/)
11. ALiiCE:
[https://aclanthology.org/2025.naacl-long.23/](https://aclanthology.org/2025.naacl-long.23/)
12. Correctness is not Faithfulness:
[https://arxiv.org/abs/2412.18004](https://arxiv.org/abs/2412.18004)
Search for additional recent research on:

- Post-hoc citation correction
- Citation attribution
- Contrastive factual verification
- Hard-negative evidence selection
- Citation hallucination
- Claim preservation
- Multi-document entailment
- Selective prediction and abstention
- Citation set optimization
- Citation faithfulness
- Evidence conflict detection
- Risk-controlled citation repair
Give special attention to papers published during 2025 and 2026 and any newer publications available when this task is executed.

Verify every reference against its original publication page.

Do not trust titles, publication years or performance figures without checking them.

For each paper, extract:

- Exact paper title
- Authors
- Publication year
- Publication venue
- DOI or official URL
- Problem statement
- Methodology
- Dataset
- Generator model
- Verification model
- Number of test examples
- Evaluation metrics
- Reported numerical results
- Metric definitions
- Experimental limitations
- Computational requirements
- Relevant table and page numbers
- Relevance to SCCR
- Potential methodological overlap
Determine whether the proposed SCCR approach has already been implemented under another name.

Do not claim novelty merely because several existing techniques have been combined.

Create:

```
docs/research/LITERATURE_REVIEW.md
docs/research/PAPER_COMPARISON.csv
docs/research/PAPER_COMPARISON.xlsx
docs/research/RESEARCH_GAP.md
docs/research/NOVELTY_ASSESSMENT.md
docs/research/PUBLISHED_METRICS.md
docs/research/SEARCH_LOG.md
```
The published metrics document must distinguish comparable and non-comparable experiments.

---

## 9. Create the master research proposal document
Before large-scale implementation, create a professional research proposal describing the complete project.

Required files:

```
docs/research/CiteRepair_RAG_Research_Proposal.md
docs/research/CiteRepair_RAG_Research_Proposal.docx
docs/research/CiteRepair_RAG_Research_Proposal.pdf
```
The document must contain:

1. Proposed paper title.
2. Abstract describing the proposed work.
3. Research background.
4. Introduction to RAG.
5. Problem statement.
6. Motivation.
7. Analysis of the previous CriticRAG methodology.
8. Limitations of existing work.
9. Literature review.
10. Research gap.
11. Research objectives.
12. Primary and secondary contributions.
13. Research questions.
14. Research hypotheses.
15. Mathematical formulation.
16. All five methodologies.
17. Proposed SCCR architecture.
18. Detailed architecture diagram.
19. Algorithm pseudocode.
20. Dataset descriptions.
21. Model descriptions.
22. Hardware requirements.
23. Experimental methodology.
24. Baseline selection.
25. Evaluation metrics and formulas.
26. Published benchmark results.
27. Target performance goals, explicitly labeled as targets.
28. Ablation study design.
29. Statistical evaluation methodology.
30. Human annotation protocol.
31. Expected limitations.
32. Ethical considerations.
33. Threats to validity.
34. Reproducibility requirements.
35. Implementation roadmap.
36. Conference submission requirements.
37. References.
Generate diagrams as actual SVG or PNG files. Embed them in the DOCX and PDF documents.

Make the proposal sufficiently detailed to explain the project to faculty, co-authors and conference reviewers.

Do not write hypothetical experimental results as achieved results.

---

## 10. Research questions and hypotheses
Use the following initial research questions.

RQ1: Can post-generation citation repair improve citation precision and recall without modifying valid claims?

RQ2: Does contrastive evidence verification outperform semantic similarity and ordinary NLI-based citation matching?

RQ3: Can multi-evidence graph optimization improve citation completeness while reducing redundant citations?

RQ4: Does selective citation repair reduce false repairs and unsupported attribution at comparable repair coverage?

RQ5: Can SCCR combined with a hallucination critic reduce unsupported content while preserving supported information?

RQ6: Does SCCR generalize across different datasets and local LLM families?

RQ7: What computational overhead does SCCR introduce?

Hypotheses:

H1: Contrastive verification reduces incorrect citation assignment compared with semantic similarity.

H2: Contrastive verification provides additional benefit over ordinary NLI.

H3: Multi-source citation assignment improves sufficient evidence coverage.

H4: Selective repair reduces false citation repairs at matched coverage.

H5: Citation repair combined with hallucination filtering preserves more useful supported information than indiscriminate claim deletion.

Treat all hypotheses as unverified until supported by experimental evidence.

---

# PHASE 2: MODEL AND DATASET DOWNLOADS

## 11. Install and configure Ollama
Check whether Ollama is installed and running.

Verify the local endpoint:

```
http://localhost:11434
```
Use the official Ollama API documentation:

[https://docs.ollama.com/](https://docs.ollama.com/)

Check available models:

```
ollama list
```
Download the primary LLM if it is missing:

```
ollama pull qwen3:4b
```
Download the secondary LLM before cross-model experiments:

```
ollama pull mistral:7b
```
Optional lightweight fallback:

```
ollama pull qwen2.5:3b
```
Verify exact model tags and availability before downloading.

Do not download all optional models automatically unless they are needed and sufficient storage is available.

Use Qwen3-4B as the primary generator.

Start with approximately:

- Context window: 4096 tokens
- Temperature: 0
- Fixed seed: 42 where supported
- Configurable output token limit
- Structured JSON output for claim extraction
- Streaming disabled during reproducible experiments
Disable thinking mode for structured tasks where supported and appropriate.

Use configurable model unloading and keep_alive settings to free GPU memory between stages.

Implement:

- Health checks
- Request timeouts
- Retry logic
- JSON validation
- Structured output parsing
- Model availability checks
- Token usage recording
- Generation latency recording
- Failure handling
- Model metadata logging
Perform a real generation test.

Inspect:

```
ollama ps
nvidia-smi
```
Determine actual GPU utilization and VRAM consumption.

Save model test results in:

```
docs/setup/MODEL_VALIDATION.md
```
Never claim a model fits in VRAM solely based on its download size.

---

## 12. Download Hugging Face models
Download and cache verified model revisions for the following roles.

Dense retrieval:

```
sentence-transformers/all-MiniLM-L6-v2
```
Semantic evidence matching:

```
BAAI/bge-small-en-v1.5
```
Optional reranking:

```
BAAI/bge-reranker-base
```
Primary NLI verifier:

```
cross-encoder/nli-deberta-v3-base
```
Alternatively, select a verified compatible DeBERTa model trained on MNLI, FEVER and ANLI if it performs better during development.

Alternative fact-checking verifier:

- MiniCheck, using its official model and implementation.
- Select a hardware-compatible variant.
Independent evaluation model:

```
google/t5_xxl_true_nli_mixture
```
Use the official ALCE evaluator configuration where feasible.

Verify model IDs, licenses, revision hashes, label mappings and expected memory requirements before downloading.

Do not download the heavyweight TRUE evaluator to the laptop automatically if disk space or RAM is insufficient. Instead, prepare an isolated cloud evaluation environment.

Do not enable arbitrary remote model code execution without inspecting its necessity and source.

Create a model manifest recording:

- Model name
- Repository ID
- Revision
- License
- Quantization
- Model size
- Download status
- Cache location
- Device assignment
- Intended role

---

## 13. Download the primary dataset: ALCE–ASQA
Official repository:

[https://github.com/princeton-nlp/ALCE](https://github.com/princeton-nlp/ALCE)

Official dataset distribution:

[https://huggingface.co/datasets/princeton-nlp/ALCE-data](https://huggingface.co/datasets/princeton-nlp/ALCE-data)

Inspect the official repository README and download script.

Clone the official repository into a separate third-party directory, or download a pinned revision.

Inspect the official download script before execution.

The official dataset archive is currently distributed through:

```
https://huggingface.co/datasets/princeton-nlp/ALCE-data/resolve/main/ALCE-data.tar
```
Verify that the URL remains valid.

Download the required dataset files using resumable downloads where supported.

Use Windows-compatible Python downloading and extraction scripts if Bash or wget is unavailable.

Validate archive integrity and safely extract files.

Inspect the actual dataset schema and available evaluation splits.

Do not hardcode dataset sizes from previous conversations or publications.

Record:

- Dataset version
- Source URL
- Download date
- License
- Number of questions
- Number of evidence documents
- Available retrieval configurations
- Question IDs
- Gold answer annotations
- Dataset split structure
- File checksums
Use the existing pre-retrieved evidence supplied with ALCE.

Do not initially download the full Wikipedia corpus or large retrieval indexes.

For each example, preserve:

- Original question ID
- Question
- Available gold answer annotations
- Retrieved documents
- Document titles
- Passage text
- Original document IDs
- Retrieval ranks
- Other available metadata
Create a normalized dataset adapter without destroying the original files.

---

## 14. Download ALCE–ELI5
Use the official ALCE distribution to obtain ELI5 data and pre-retrieved evidence.

Prepare ELI5 for long-form answer generation and fine-grained citation evaluation.

Inspect the official claim annotations and evaluation requirements.

Keep its development and test configurations separate from ASQA.

---

## 15. Download RAGTruth
Official repository:

[https://github.com/ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth)

Download the official dataset and inspect the actual file structure.

Implement loaders for source information, generated responses and human-annotated hallucination spans.

Preserve:

- Response ID
- Source ID
- Task type
- Original generator model
- Original response
- Source evidence
- Annotation labels
- Character offsets
- Annotation metadata
- Official train/test assignments
Join response records to source information using verified identifiers.

Use RAGTruth primarily for hallucination detection evaluation.

Do not apply the original annotation labels to newly generated or repaired answers.

Respect source-level grouping to prevent related responses leaking across splits.

Distinguish context-unsupported information from information that is factually true but absent from the source, following the official annotations and evaluation protocol.

---

## 16. Construct development and test splits
Prevent data leakage throughout all experiments.

Use:

- Official training data where available.
- Separate development data for threshold calibration.
- Untouched official evaluation data for final reporting.
If the benchmark provides only a released evaluation collection, use separate external development examples or explicitly designate a held-out subset and report that the experiment is not directly comparable with full-benchmark results.

Create deterministic split manifests.

Suggested seeds:

```
42
123
456
```
Never tune thresholds, prompts or weights using the final test results.

Create:

```
data/manifests/
data/raw/
data/processed/
data/splits/
```
Implement automated duplicate detection and split leakage tests.

---

# PHASE 3: PROJECT ARCHITECTURE

## 17. Create a modular research repository
Use the following structure as a starting point:

```
CiteRepair-RAG/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
├── configs/
│   ├── models.yaml
│   ├── datasets.yaml
│   ├── retrieval.yaml
│   ├── thresholds.yaml
│   └── experiments.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── manifests/
│   ├── splits/
│   └── annotations/
├── docs/
│   ├── setup/
│   ├── research/
│   ├── architecture/
│   └── experiments/
├── src/
│   └── citerepair/
│       ├── schemas/
│       ├── datasets/
│       ├── retrieval/
│       ├── generation/
│       ├── claims/
│       ├── verification/
│       ├── repair/
│       ├── graph/
│       ├── critics/
│       ├── baselines/
│       ├── evaluation/
│       ├── pipelines/
│       └── utils/
├── prompts/
├── experiments/
├── scripts/
├── tests/
├── notebooks/
├── third_party/
├── results/
│   ├── raw/
│   ├── predictions/
│   ├── metrics/
│   ├── tables/
│   ├── figures/
│   ├── ablations/
│   └── logs/
├── paper/
│   ├── main.tex
│   ├── references.bib
│   ├── sections/
│   ├── figures/
│   └── tables/
└── app.py
```
Use clear interfaces, type hints, validated schemas, configuration-driven behavior, structured logging and documented functions.

Avoid unnecessary microservices, Docker containers, databases and complex infrastructure.

The project must remain runnable on a single laptop.

---

## 18. Final proposed pipeline
Implement this architecture:

```
ALCE Dataset / User Question
              |
              v
      Hybrid Retrieval
 BM25 + Dense + RRF + Reranking
              |
              v
    Local LLM via Ollama
              |
              v
   Initial Answer with Citations
              |
              v
 Atomic Claim and Citation Extraction
              |
              v
      Existing Citation Audit
              |
              v
  Semantic Candidate Evidence Search
              |
              v
      NLI Evidence Verification
              |
              v
   Contrastive Evidence Verification
              |
              v
  Multi-Evidence Graph Optimization
              |
              v
      Selective Repair Decision
              |
     +--------+--------+
     |        |        |
    Keep    Repair   Unresolved /
    Valid   Citation  Unsupported
     |        |        |
     +--------+--------+
              |
              v
 Optional Hallucination Critic
              |
              v
 Claim-Preserving Final Reconstruction
              |
              v
 Independent Scientific Evaluation
```
Generate professional versions of this diagram in:

- Mermaid
- SVG
- PNG
- PDF
Also generate individual methodology diagrams, data flow diagrams and experimental workflow diagrams.

Use publication-quality readable labels and consistent notation.

---

# PHASE 4: CORE RAG IMPLEMENTATION

## 19. Retrieval pipeline
Implement:

1. BM25 lexical retrieval.
2. Dense semantic retrieval.
3. Reciprocal Rank Fusion.
4. Optional cross-encoder reranking.
5. Pre-retrieved evidence loading.
6. Stable document identifier mapping.
7. Evidence caching.
Use normalized vector similarity.

Implement RRF:

```
RRF(d) = sum over rankings of 1 / (k + rank(d))
```
Start with an RRF constant of 60, configurable through YAML.

For ALCE experiments, support two conditions:

- Official supplied retrieval order.
- Our hybrid reranking of the supplied candidate pool.
Clearly distinguish reranking a pre-retrieved pool from full-corpus retrieval.

For controlled citation repair comparisons, give every methodology the same permitted evidence pool.

Record which documents were visible to the generator and which additional documents were available only during repair.

Do not use gold answers or hidden benchmark annotations as retrieval evidence.

---

## 20. Initial answer generation
Use Qwen3-4B through Ollama.

Generate answers with explicit document citations using stable citation markers such as:

```
Python was first released in 1991 [1].
```
Implement a structured generation prompt requiring:

- Answers based on supplied evidence.
- Explicit citations.
- No fabricated document IDs.
- Appropriate uncertainty.
- Abstention when evidence is insufficient.
Do not make the generator artificially produce incorrect citations for the natural-error experiments.

Save the exact original generated answer.

Save:

- Question ID
- Model ID and revision
- Model parameters
- Prompt version
- Prompt content or reproducible hash
- Evidence supplied
- Initial response
- Generation latency
- Token counts
- Seed
- Errors
Generate each initial answer once and cache it.

Reuse identical initial answers across all post-generation methods.

---

## 21. Atomic claim extraction
Implement atomic factual claim extraction using a configurable local LLM and optional deterministic preprocessing.

Extract independently verifiable factual propositions.

For example:

```
Python was developed by Guido van Rossum and
first released in 1991 [2].
```
Extract:

```
Claim 1: Python was developed by Guido van Rossum.
Claim 2: Python was first released in 1991.
```
Preserve:

- Original claim text
- Normalized claim text
- Start and end character offsets
- Original sentence
- Citation IDs
- Entities
- Numerical quantities
- Units
- Dates
- Negations
- Modal expressions
- Qualifiers
- Claim dependencies
Use validated JSON schemas.

Detect when extraction introduces information not present in the original answer.

Never treat an extracted paraphrase as permission to modify the original response.

Implement extraction accuracy tests using manually prepared examples.

Handle compound statements, repeated claims, multiple citations and citation markers at sentence or clause boundaries.

---

# PHASE 5: IMPLEMENT ALL FIVE METHODOLOGIES

## 22. Methodology 1: Semantic Citation Repair (SCR)
Implement a semantic similarity baseline.

For every claim:

1. Generate the claim embedding.
2. Retrieve candidate document embeddings.
3. Compute cosine similarity.
4. Rank candidate evidence.
5. Select the highest-scoring source if it meets the configured threshold.
6. Preserve the original claim text.
Use:

```
Similarity(c,d) = dot(c,d) / (norm(c) × norm(d))
```
Test:

- Missing citations
- Incorrect citations
- Multiple equally relevant documents
- Semantically similar contradictory passages
This methodology is a baseline, not the novel research contribution.

---

## 23. Methodology 2: NLI-Based Citation Repair (NCR)
Implement Natural Language Inference verification.

Given a claim and evidence passage, produce:

- Entailment probability
- Neutral probability
- Contradiction probability
Evidence is the premise and the claim is the hypothesis.

Verify the model's actual label mapping.

Do not assume that output class indexes are consistent between models.

Use a configurable starting rule such as:

```
Entailment >= 0.80
Contradiction <= 0.10
```
Calibrate thresholds using development data only.

Implement passage truncation checks and evidence span selection.

Do not silently truncate decisive evidence.

Select supporting evidence using NLI rather than semantic similarity alone.

---

## 24. Methodology 3: Contrastive Evidence Citation Repair (CECR)
This is the primary candidate research contribution.

The purpose is to distinguish sufficient supporting evidence from deceptively similar but insufficient or contradictory evidence.

For each claim, obtain:

- Potentially supporting passages.
- Semantically similar hard negatives.
- Numerically inconsistent passages.
- Entity-mismatched passages.
- Temporally inconsistent passages.
- Negation mismatches.
- Qualifier mismatches.
- Passages with unsupported causal interpretations.
- Incomplete evidence.
Develop factual consistency features.

Use a candidate scoring function:

```
Score(c,d) =
    alpha × Entailment(c,d)
  + beta × SemanticRelevance(c,d)
  - gamma × Contradiction(c,d)
  - delta × FactualMismatch(c,d)
```
All coefficients must be configurable.

Calibrate scores and weights using development data.

Implement contrastive verification using one or both of the following approaches.

### Approach A: Evidence contrast
Compare a candidate supporting document against identified hard-negative alternatives.

Compute a contrastive separation margin.

```
Margin = supporting_candidate_score
         - highest_hard_negative_score
```
Do not treat a second genuinely supporting document as a hard negative merely because it has a lower rank.

### Approach B: Claim perturbation contrast
Construct minimally altered alternative claims by changing:

- Entity
- Number
- Date
- Unit
- Negation
- Temporal qualifier
- Strength of assertion
Compare how the same candidate evidence scores the original claim and its carefully verified alternatives.

For example:

```
Original claim:
Python was first released in 1991.

Contrastive claim:
Python was first released in 1995.
```
A reliable verifier should prefer the claim supported by the evidence.

Do not assume every synthetic perturbation creates a false claim. Validate that the altered claim is genuinely incompatible with the candidate evidence, or exclude it.

Use separate development and test perturbation templates.

Do not use ground-truth test labels during actual citation repair.

Evaluate whether contrastive verification adds value beyond ordinary NLI.

Do not call the scoring function a novel trained contrastive learning model unless contrastive training has actually been performed.

---

## 25. Methodology 4: Multi-Evidence Graph Citation Repair (MEGCR)
Implement a bipartite claim-evidence graph using NetworkX or an equivalent data structure.

Graph nodes:

- Atomic claims
- Evidence passages
- Supporting evidence spans
Graph edges:

- Entailment score
- Contradiction score
- Relevance score
- Contrastive score
- Evidence sufficiency information
Use weighted graph edges to represent evidence support.

Implement minimal sufficient evidence selection.

Optimize:

```
Objective =
    number_of_selected_citations
    + lambda × estimated_repair_risk
```
Subject to sufficient claim coverage.

Use greedy set cover as an initial implementation.

Optionally compare against exact search or an integer optimization solver for small candidate sets.

Support:

- One claim supported by one document.
- Multiple claims supported by one document.
- A compound statement requiring several documents.
- Genuine multi-hop claims requiring joint verification.
Do not infer joint entailment simply because individual documents are semantically relevant.

Explicitly verify selected evidence combinations.

Do not force a citation set when adequate evidence is unavailable.

Measure whether this methodology improves citation recall and reduces unnecessary citation count.

---

## 26. Methodology 5: Selective Contrastive Citation Repair (SCCR)
This is our final integrated proposed methodology.

Combine:

1. Semantic candidate retrieval.
2. NLI evidence verification.
3. Contrastive evidence verification.
4. Multi-evidence graph optimization.
5. Selective citation correction.
Implement two configurations:

### SCCR-Lite

- Semantic candidate retrieval
- NLI
- Contrastive verification
- Selective repair

### SCCR-Full

- Semantic candidate retrieval
- NLI
- Contrastive verification
- Multi-evidence graph optimization
- Selective repair
The graph component should be invoked only when appropriate, rather than processing every simple claim unnecessarily.

The selective decision module must support:

```
KEEP_CITATION
REPLACE_CITATION
ADD_CITATION
REMOVE_REDUNDANT_CITATION
REJECT_INVALID_CITATION
DEFER_UNCERTAIN_REPAIR
FLAG_UNSUPPORTED_CLAIM
FLAG_CONTRADICTED_CLAIM
```
Decision rules:

- Keep existing valid citations.
- Repair incorrect citations only when reliable alternative evidence exists.
- Add missing citations only when verified.
- Reject nonexistent citation IDs.
- Do not attach citations to unsupported claims simply to increase citation recall.
- Distinguish insufficient evidence from contradiction.
- Do not silently resolve conflicting evidence.
- Abstain from uncertain repairs.
Calibrate selective thresholds using development data.

Produce risk-coverage curves showing the trade-off between repair coverage and false attribution risk.

Compare SCCR at matched repair coverage against ordinary NLI and semantic matching.

---

# PHASE 6: HALLUCINATION CRITIC AND CLAIM PRESERVATION

## 27. Implement two independent operating modes

### Mode A: Citation-only SCCR
This mode must:

- Change citation markers only.
- Add verified missing citations.
- Remove invalid or redundant citations when appropriate.
- Preserve all original factual claim text.
- Never regenerate or paraphrase the answer.
Verify exact text preservation after removing citation markers.

Target:

```
Exact claim text preservation = 100%
```
This is a software invariant, not an empirical research breakthrough.

With fixed claims and a fixed permitted evidence collection, citation-only repair cannot reduce the underlying evidence-unsupported claim rate.

### Mode B: SCCR + Hallucination Critic
This mode must:

- Perform citation repair.
- Identify claims unsupported anywhere in the permitted evidence.
- Identify contradicted claims.
- Remove, flag or explicitly abstain from unsupported content.
- Preserve supported claims.
- Avoid generating new unsupported factual statements.
Recheck modified output for newly introduced errors.

Do not delete an entire sentence when only one atomic claim is unsupported unless the remaining text cannot be safely reconstructed.

Prefer deterministic span-based reconstruction.

If an LLM is used for reconstruction, reverify every changed or newly introduced claim.

Report the results of both modes separately.

---

# PHASE 7: CUSTOM CITATION CORRUPTION BENCHMARK

## 28. Create a controlled citation repair dataset
Develop a reproducible citation corruption benchmark using verified claim-evidence examples.

Initial pilot: approximately 100 validated examples.

Larger benchmark goal: approximately 1,000 examples.

Include:

Error category | Target examples

Random incorrect citation | 100

Semantically similar incorrect citation | 100

Missing citation | 100

Fabricated citation ID | 100

Numerical or date inconsistency | 100

Entity inconsistency | 100

Contradictory evidence | 100

Incomplete multi-source evidence | 100

Redundant citation | 100

Correct uncorrupted controls | 100
For every example, store:

- Example ID
- Original claim
- Original evidence
- Valid citation sets
- Corrupted citation
- Corruption type
- Expected repair action
- Repairability status
- Original source
- Human validation status
Some claim-evidence cases may allow multiple valid citation sets. Do not assume a single gold source is the only acceptable source.

Keep separate tracks for:

- Citation-only corruption
- Claim or evidence factual corruption
- Naturally occurring model-generated citation errors
Avoid mixing these categories when calculating metrics.

Do not generate synthetic test labels using the same critic being evaluated and treat them as independent ground truth.

Prepare a human validation workflow.

---

# PHASE 8: BASELINES AND CONTROLLED EXPERIMENTS

## 29. Implement baseline methodologies
Required experimental configurations:

```
B0: Original generated RAG answer
B1: Vanilla RAG
B2: Hybrid RAG
B3: Original CriticRAG claim deletion
B4: Keyword-based citation repair
B5: Semantic citation repair
B6: CiteFix-inspired keyword + semantic repair
B7: BERTScore citation repair
B8: Local LLM-based citation repair
B9: Official ALCE post-hoc citation baseline
M1: NLI citation repair
M2: Contrastive citation repair
M3: Multi-evidence graph citation repair
P1: SCCR-Lite
P2: SCCR-Full
P3: SCCR-Full + hallucination critic
```
Inspect the official ALCE repository for its post_hoc_cite.py implementation.

Attempt an exact reproduction where practical.

For CiteFix and other published methods, use official implementations when available and compatible.

If only the core methodological idea can be reproduced, explicitly label the implementation as inspired rather than exact reproduction.

Never misrepresent an approximate implementation as the original published system.

Ensure every post-generation method receives identical initial drafts and permitted evidence pools.

Compare retrieval variants separately from citation repair variants.

---

## 30. Experiment execution stages

### Stage A: Smoke test
Use 5–10 examples.

Verify:

- Dataset loading
- Generation
- Atomic claim extraction
- Citation parsing
- All repair methods
- Final reconstruction
- Metric calculations
- Logging
- Resumption
- GPU memory behavior

### Stage B: Development pilot
Use approximately 30–50 development examples.

Compare:

- Semantic repair
- Ordinary NLI
- Contrastive repair
- SCCR-Lite
- SCCR-Full
Calibrate thresholds and scoring weights.

Record initial observations.

Do not report development performance as final benchmark performance.

### Stage C: Held-out evaluation
Target approximately 300 held-out ASQA examples initially.

Use all eligible held-out examples where computationally feasible.

Freeze the model configuration, thresholds, prompts and evaluation protocol before execution.

### Stage D: Cross-dataset evaluation
Evaluate on ELI5 and the controlled citation corruption benchmark.

### Stage E: Cross-model evaluation
Repeat selected primary experiments using Mistral-7B.

Use CPU offloading or smaller context windows if necessary.

Do not silently substitute another generator and label the results Mistral.

### Stage F: Hallucination evaluation
Evaluate detection using the official RAGTruth test protocol.

Evaluate SCCR's repaired outputs using independent verification and fresh human annotations where required.

### Stage G: Full benchmark
Run the complete applicable benchmark split when sufficient resources are available.

Report actual processed counts and any failures.

Implement periodic checkpoints, resumable processing and cached inference.

Do not launch unlimited experiments without resource limits.

---

# PHASE 9: EVALUATION METRICS

## 31. Citation quality metrics
Implement:

### Citation precision

```
CP = Correct citation links / Total citation links
```

### Citation recall

```
CR = Claims with sufficient cited evidence / Total factual claims
```

### Citation F1

```
F1 = 2 × CP × CR / (CP + CR)
```
These custom atomic claim-level metrics must have separate names from official ALCE metrics if their definitions differ.

Use the official ALCE evaluation code for directly comparable published results.

### Citation Repair Success Rate

```
CRSR =
Successfully repaired initial citation errors
/
Initially repairable citation errors
```

### False Repair Rate

```
FRR =
Previously valid citations made incorrect
/
Initially valid citations
```

### Invalid Citation Rate

```
ICR =
Nonexistent or invalid citation IDs
/
Total citation IDs
```

### Citation Repair Coverage

```
Repair Coverage =
Initially erroneous claims on which repair was attempted
/
Initially erroneous claims
```
Measure repair precision among attempted repairs separately.

### Redundant Citation Rate
Measure unnecessary references that do not contribute supporting information.

### Multi-Evidence Sufficiency
Measure the proportion of multi-source claims receiving sufficient jointly supporting citations.

---

## 32. Hallucination and attribution metrics
Implement:

### Unsupported-Claim Rate

```
UCR =
Unsupported or contradicted factual claims
/
Total evaluable factual claims
```
Use mutually exclusive labels to avoid counting the same claim twice.

### Contradiction Rate

```
Contradiction Rate =
Contradicted claims
/
Total factual claims
```

### Incorrect Attribution Rate

```
IAR =
Supported claims with incorrect citations
/
Total factual claims
```

### Citation Laundering Rate

```
CLR =
Initially unsupported claims newly assigned insufficient
or misleading citations
/
Initially unsupported claims
```

### Response-Level Hallucination Rate

```
RHR =
Responses containing at least one hallucination
/
Total eligible responses
```

### Detection metrics

- Precision
- Recall
- F1
- Confusion matrix
- False positive rate
- False negative rate
- Hallucination span F1
Use RAGTruth's official label interpretation and metric protocol where possible.

Distinguish unsupported claims from factually incorrect claims.

---

## 33. Information preservation metrics
Implement:

### Supported Claim Retention

```
SCR =
Initially supported claims preserved
/
Initially supported claims
```

### Supported Claim Deletion Rate

```
SCDR =
Initially supported claims removed
/
Initially supported claims
```

### Exact Text Preservation
Measure whether answer text remains unchanged after removing citation markers.

### Newly Introduced Hallucination Rate
Measure unsupported claims introduced during repair or reconstruction.

### Answer completeness
Measure whether required answer information is preserved.

### Answer correctness
Use official benchmark-specific correctness metrics.

Also report:

- Answer length
- Number of factual claims before and after repair
- Answer coverage
- Abstention rate
- Unresolved citation rate
Do not assign perfect hallucination or citation scores to empty responses.

Define zero-denominator cases as undefined or not applicable and document the aggregation policy.

---

## 34. Citation faithfulness
Distinguish clearly between:

1. Citation correctness: whether cited evidence supports a claim.
2. Citation completeness: whether sufficient evidence is cited.
3. Causal citation faithfulness: whether evidence actually influenced the generation.
Post-generation citation repair does not prove that repaired sources influenced the original generation.

Do not claim causal citation faithfulness improvement solely from better citation precision.

Optionally implement a separate controlled evidence intervention experiment:

- Remove supporting evidence.
- Remove irrelevant evidence as a placebo.
- Replace a factual value.
- Introduce contradictory evidence.
- Regenerate the answer under controlled conditions.
Measure evidence responsiveness.

Label these as behavioral evidence-dependence experiments.

They are secondary to the core citation repair research.

---

## 35. Retrieval and computational metrics
Retrieval:

- Recall@K
- Precision@K
- MRR
- nDCG@K
Only calculate retrieval metrics when suitable gold relevance judgments are available.

Efficiency:

- Mean latency
- Median latency
- P90 latency
- P95 latency
- Repair latency per claim
- End-to-end latency
- Number of NLI calls
- Number of LLM calls
- Number of retrieval calls
- Input and output token counts
- GPU memory usage
- System RAM usage
- Model loading overhead
- Throughput
Measure cold-start and warm-inference latency separately.

Report hardware and batch configuration alongside efficiency results.

---

# PHASE 10: PUBLISHED METRIC COMPARISON

## 36. Compare with previous research
Use published ALCE, CiteFix, ReClaim, RAGTruth and other directly relevant results.

The following historical figures are starting references that must be checked against original paper tables.

ALCE ASQA:

Method | Citation precision | Citation recall

ChatGPT vanilla | 72.5% | 73.6%

GPT-4, 5 passages | 75.6% | 68.5%

GPT-4, 20 passages | 76.5% | 73.0%

ChatGPT with reranking | 81.6% | 84.8%
ALCE ELI5:

Method | Citation precision | Citation recall

ChatGPT vanilla | 50.0% | 51.1%

GPT-4, 20 passages | 53.4% | 48.5%

ChatGPT with reranking | 67.8% | 69.3%
Verify exact model settings, dataset splits, metric definitions, aggregation and reported values before including them.

Create two separate comparisons:

1. Published historical results.
2. Our controlled reproduced or inspired baseline results.
Do not claim state-of-the-art performance by comparing different datasets, generators, metrics, evidence pools or test subsets.

Never compare response-level hallucination detection F1 directly with unsupported-claim rate.

Produce tables containing:

- Method
- Dataset
- Model
- Sample size
- Citation precision
- Citation recall
- Citation F1
- Unsupported-claim rate
- Supported-claim retention
- Repair success rate
- False repair rate
- Latency
- Confidence intervals
- Source
Use N/A for genuinely unavailable values.

---

## 37. Initial research performance goals
These are aspirational objectives, not predetermined experimental results.

- ASQA citation precision: approximately 88%.
- ASQA citation recall: approximately 85%.
- ELI5 citation precision: approximately 78%.
- ELI5 citation recall: approximately 75%.
- Citation repair success rate: at least 85%.
- False repair rate: below 3%.
- Invalid citation ID rate: 0%.
- Citation laundering rate: below 5%.
- Exact text preservation in citation-only mode: 100%.
- Supported claim retention in critic mode: at least 98%.
- Unsupported-claim reduction in critic mode: approximately 30% relative to the matched baseline or better.
Reassess these targets using development results.

The actual success criterion is scientifically supported improvement over appropriately matched baselines.

Do not manipulate evaluation logic, exclude unfavorable examples or change thresholds on the test set to achieve these targets.

Negative or mixed experimental results must also be documented.

---

# PHASE 11: ABLATION STUDIES AND STATISTICAL ANALYSIS

## 38. Ablation studies
Compare:

1. Full SCCR.
2. SCCR without contrastive verification.
3. SCCR without NLI.
4. SCCR without factual mismatch features.
5. SCCR without evidence graph optimization.
6. SCCR without selective repair.
7. SCCR without atomic claim extraction.
8. SCCR without reranking.
9. SCCR without hallucination filtering.
10. SCCR with evidence contrast only.
11. SCCR with claim perturbation contrast only.
The most important scientific comparison is:

```
Ordinary NLI versus NLI + contrastive verification
```
Use matched evidence pools, comparable repair coverage and computational budgets.

If a component provides no meaningful improvement, report that finding and consider simplifying the architecture.

---

## 39. Hyperparameter analysis
Evaluate development configurations such as:

- Candidate evidence count: 3, 5, 10, 20.
- Entailment thresholds: 0.60, 0.70, 0.80, 0.90.
- Contradiction thresholds: 0.05, 0.10, 0.20.
- Contrastive margins: development-calibrated values.
- Factual mismatch penalty weights.
- Maximum selected citation count: 1, 2, 3, 5.
- Different graph optimization strategies.
Avoid unnecessary exhaustive search.

Use efficient, documented development-set experiments.

Freeze the chosen configuration before final testing.

---

## 40. Statistical analysis
Implement:

- Paired bootstrap confidence intervals.
- Appropriate paired significance tests.
- Effect sizes.
- Multiple-comparison correction.
- Mean and standard deviation across applicable seeds.
- Query-level and claim-level aggregation.
- Risk-coverage curves.
- Calibration analysis.
- Error category analysis.
Use question-level or source-level resampling to account for multiple related claims within a response.

Do not treat every claim as statistically independent.

Report uncertainty alongside average scores.

---

## 41. Human evaluation
Create blinded human annotation exports in CSV and XLSX formats.

Include:

- Anonymous example ID.
- Claim.
- Evidence.
- Cited source.
- Original response.
- Repaired response.
- Support label.
- Citation correctness label.
- Citation completeness label.
- Preservation label.
- Reviewer confidence.
- Comments.
Randomize method order and hide system names.

Prepare annotation guidelines with concrete examples.

Use at least two independent reviewers where feasible.

Create adjudication procedures for disagreements.

Calculate Cohen's kappa or Krippendorff's alpha where appropriate.

Start with approximately 100–200 paired responses, depending on available resources.

Do not invent human judgments.

Mark unannotated examples as pending.

---

# PHASE 12: EXPERIMENT MANAGEMENT AND REPRODUCIBILITY

## 42. Implement experiment commands
Create a CLI and documented PowerShell-compatible commands for:

```
Environment inspection
Dependency setup
Model downloading
Dataset downloading
Dataset validation
Smoke tests
Answer generation
Individual methodology execution
Full SCCR execution
Baseline comparison
Hallucination evaluation
Ablation studies
Statistical analysis
Human annotation export
Result visualization
Research report generation
```
Provide commands similar to:

```
uv run python scripts/check_environment.py
uv run python scripts/download_models.py
uv run python scripts/download_datasets.py
uv run python scripts/validate_datasets.py
uv run python scripts/smoke_test.py
uv run python experiments/run_experiment.py --config configs/pilot.yaml
uv run python experiments/run_ablation.py
uv run python experiments/analyze_results.py
uv run python scripts/generate_research_report.py
```
These commands must correspond to real implemented scripts.

Implement:

- Resume support
- Sample limits
- Dataset selection
- Method selection
- Model selection
- Random seed
- Device selection
- Batch size
- Timeout
- Experiment output directory
- Configuration hashing
Each run must receive a unique ID.

Do not overwrite previous experimental outputs.

---

## 43. Resource management
Optimize for the RTX 4050 and 16 GB RAM.

Implement:

- Sequential model loading.
- Model unloading between stages.
- Configurable CPU/GPU assignment.
- Embedding caches.
- NLI prediction caches.
- Initial answer caching.
- Claim extraction caching.
- Small batch sizes.
- Context length limits.
- Disk-space checks.
- GPU memory monitoring.
- Graceful CUDA out-of-memory recovery.
- Partial experiment checkpoints.
- Retry limits.
Use cached intermediate results where appropriate.

Cache keys must incorporate model revisions, prompts, evidence, configurations and relevant parameters.

Do not reuse invalid or stale cache results.

If GPU memory is insufficient, reduce batch size or offload to CPU and record the configuration change.

Prepare an optional Google Colab notebook for heavyweight official evaluation.

The notebook must accept exported predictions without regenerating answers.

Do not silently use a smaller or quantized replacement evaluator and label its results as identical to the official evaluator.

---

# PHASE 13: VISUALIZATION AND DASHBOARD

## 44. Generate research figures
Create publication-quality plots for:

1. Citation precision comparison.
2. Citation recall comparison.
3. Citation F1 comparison.
4. Unsupported-claim rate.
5. Supported-claim retention.
6. Citation repair success rate.
7. False repair rate.
8. Citation laundering rate.
9. Latency comparison.
10. Ablation study.
11. Precision-recall curves.
12. Risk-coverage curves.
13. Confusion matrices.
14. Error category distribution.
15. Cross-dataset comparison.
16. Cross-model comparison.
17. Performance versus computational cost.
18. Before-and-after claim counts.
19. Contrastive score distributions.
20. Calibration curves.
Generate PNG, SVG and PDF versions suitable for research documents and IEEE papers.

Use measured data only.

Show confidence intervals when available.

Clearly label illustrative visualizations.

---

## 45. Create a Streamlit research dashboard
After the core implementation is stable, create a lightweight Streamlit dashboard.

Features:

- Enter a custom question.
- Select an available local LLM.
- Select a dataset example.
- View retrieved evidence.
- View original generated answer.
- View atomic claims.
- View existing citations.
- View claim verification results.
- View NLI probabilities.
- View contrastive evidence scores.
- View evidence graph.
- View selected repair actions.
- View final repaired answer.
- Highlight repaired citations.
- Highlight unsupported claims.
- Compare individual methodologies.
- Display saved experimental metrics.
- Download claim verification traces.
- Download result tables.
Include separate citation-only and citation-plus-critic modes.

The dashboard must use the actual research implementation.

Do not hardcode impressive-looking metrics or simulate backend functionality.

---

# PHASE 14: TESTING

## 46. Automated tests
Implement meaningful unit and integration tests for:

- Dataset loading.
- Citation parsing.
- Stable document IDs.
- Missing citation handling.
- Fabricated citation handling.
- Claim extraction.
- Character offsets.
- Semantic scoring.
- NLI label mapping.
- Contradiction detection.
- Contrastive verification.
- Numerical mismatches.
- Date mismatches.
- Entity mismatches.
- Negation mismatches.
- Multi-document evidence.
- Graph optimization.
- Citation replacement.
- Redundant citation removal.
- Unsupported claim detection.
- Exact text preservation.
- Final answer reconstruction.
- Metric calculations.
- Empty answers.
- Zero denominators.
- Cache invalidation.
- Experiment resumption.
- Failed requests.
- Missing models.
- Dataset leakage prevention.
Use:

```
uv run pytest
uv run ruff check .
```
Include manually calculated metric fixtures.

Test that citation-only repair cannot alter factual claim text.

Test that invalid citation IDs are not emitted.

Do not mark tests as passed unless actually executed successfully.

---

# PHASE 15: CONFERENCE PAPER AND FINAL RESEARCH DOCUMENTS

## 47. Prepare the conference paper structure
Create an IEEE LaTeX research paper template.

Include:

1. Title
2. Authors and affiliations placeholders
3. Abstract
4. Keywords
5. Introduction
6. Problem formulation
7. Related work
8. Research gap
9. Proposed methodology
10. Mathematical formulation
11. Architecture diagram
12. Experimental setup
13. Datasets
14. Baselines
15. Evaluation metrics
16. Results
17. Ablation study
18. Statistical analysis
19. Human evaluation
20. Error analysis
21. Computational efficiency
22. Limitations
23. Ethical considerations
24. Conclusion
25. Future work
26. References
Generate valid BibTeX entries from verified publications.

Do not invent authors, affiliations, DOI numbers, conference details or citations.

Do not create a fabricated results section.

If experiments are incomplete, clearly mark the appropriate sections as pending empirical validation.

Once experiments are complete, populate results directly from actual experiment files.

Use the target conference's current author guidelines once a venue is selected.

---

## 48. Generate final research documentation
Create:

```
docs/research/RESEARCH_OBJECTIVES.md
docs/research/PROBLEM_STATEMENT.md
docs/research/RESEARCH_QUESTIONS.md
docs/research/HYPOTHESES.md
docs/research/RESEARCH_GAP.md
docs/research/NOVELTY_ASSESSMENT.md
docs/research/METHODOLOGY.md
docs/research/MATHEMATICAL_FORMULATION.md
docs/research/METRIC_DEFINITIONS.md
docs/research/DATASET_REPORT.md
docs/research/BASELINE_COMPARISON.md
docs/research/EXPERIMENTAL_PROTOCOL.md
docs/research/HUMAN_ANNOTATION_GUIDELINES.md
docs/research/LIMITATIONS.md
docs/research/THREATS_TO_VALIDITY.md
docs/research/CONFERENCE_READINESS.md
docs/research/FINAL_RESEARCH_REPORT.docx
docs/research/FINAL_RESEARCH_REPORT.pdf
```
The final research report must describe:

- What has been implemented.
- What has been tested.
- What has not been completed.
- Actual experimental results.
- Comparisons with prior research.
- Proposed and validated contributions.
- Failed experiments.
- Unexpected findings.
- Limitations.
- Reproducibility instructions.
- Requirements remaining before submission.

---

# PHASE 16: EXECUTION MANAGEMENT

## 49. Maintain persistent project progress
Create:

```
AGENTS.md
PROJECT_STATUS.md
TASKS.md
DECISIONS.md
BLOCKERS.md
EXPERIMENT_LOG.md
```
AGENTS.md must contain permanent project instructions, architecture decisions, research constraints, scientific integrity rules and resource limitations.

Update PROJECT_STATUS.md after each completed phase.

TASKS.md must track pending, in-progress, completed and blocked tasks.

DECISIONS.md must explain important implementation and scientific decisions.

BLOCKERS.md must record unresolved issues and their exact causes.

EXPERIMENT_LOG.md must record experiment IDs, configurations, datasets, models, timestamps, results and output locations.

This is necessary so that future Codex sessions can resume the project without losing research context.

Use incremental Git commits where appropriate.

Do not commit model weights, large raw datasets, private data or unnecessary caches.

Do not push the repository to a remote service without permission.

---

## 50. Scientific integrity rules
These rules are mandatory.

- Never fabricate experimental results.
- Never fabricate research paper references.
- Never fabricate human annotations.
- Never fabricate screenshots or successful terminal output.
- Never report target metrics as achieved metrics.
- Never hide failed examples.
- Never modify test data to improve scores.
- Never tune using final test labels.
- Never compare fundamentally different metrics as equivalent.
- Never claim statistical significance without testing.
- Never claim novelty without reviewing closely related work.
- Never equate citation correctness with causal citation faithfulness.
- Never assume unsupported information is necessarily factually false.
- Never claim conference acceptance is guaranteed.
- Never allow the same verifier to serve as the only independent evidence of its own success.
Distinguish every experimental result as:

```
PUBLISHED_RESULT
REPRODUCED_RESULT
OUR_MEASURED_RESULT
DEVELOPMENT_RESULT
ILLUSTRATIVE_TARGET
PENDING_RESULT
```
If the proposed method performs worse than a baseline, investigate and report the finding.

---

## 51. Definition of project completion
The implementation is complete only when:

- Environment has been inspected.
- Dependencies have been installed or blockers documented.
- Ollama is functional.
- Required local models are available.
- Primary datasets have been downloaded and validated.
- Research proposal DOCX and PDF exist.
- Literature review has been prepared.
- Research gap and novelty assessment have been documented.
- All five methodologies have been implemented.
- SCCR-Lite and SCCR-Full are functional.
- Citation-only and critic modes are functional.
- Required baselines have been implemented or limitations documented.
- Evaluation metrics have been tested.
- A real smoke experiment has completed.
- A development pilot has completed where resources permit.
- Actual metrics have been generated.
- Experiment failures have been recorded.
- Architecture diagrams have been generated.
- Ablation experiments are implemented.
- Independent evaluation is implemented or its remaining requirements documented.
- Human annotation templates exist.
- Dashboard is functional.
- Research paper draft exists.
- Reproducibility instructions are available.
Conference readiness additionally requires sufficient held-out experiments, defensible novelty, appropriate independent evaluation, statistical analysis and author review.

A working application alone does not establish conference readiness.

---

# FINAL EXECUTION INSTRUCTIONS
Begin with environment inspection immediately.

Do not respond with only a theoretical project plan.

First inspect the machine and repository, then create the project status files and environment audit.

Install missing dependencies and download the primary Ollama model when permitted.

Download and validate the official ALCE dataset.

Prepare the initial literature review and research proposal documents.

Implement the system incrementally.

Run tests after completing each major module.

Execute a small real smoke experiment before starting expensive full-dataset experiments.

Prioritize:

1. Environment setup.
2. Research documentation.
3. ALCE–ASQA dataset.
4. Qwen3-4B inference.
5. Original baseline RAG.
6. Atomic claim extraction.
7. Semantic citation repair.
8. NLI citation repair.
9. Contrastive citation repair.
10. Multi-evidence graph repair.
11. Full SCCR.
12. Hallucination critic.
13. Evaluation metrics.
14. Development experiments.
15. Held-out experiments.
16. Ablation studies.
17. Cross-dataset and cross-model experiments.
18. Final research paper.
Proceed autonomously through ordinary implementation decisions.

Request approval only when genuinely necessary, such as administrative installation, destructive operations, unexpectedly large downloads or resource limitations.

If the execution context becomes insufficient to complete all phases, preserve completed work, update PROJECT_STATUS.md, document blockers and provide the exact next commands.

At every checkpoint, report actual completed files, executed commands, test results, measured metrics and remaining tasks.

Start now with PHASE 0.
