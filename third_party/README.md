# Optional official ALCE evaluator checkout

The local `ALCE/` checkout was inspected at commit `246c476a4edfc564266b7346b6e29ef4861ae937` from [princeton-nlp/ALCE](https://github.com/princeton-nlp/ALCE). It is excluded from the project Git repository because it is third-party code; this file pins the revision for reproducibility.

To restore the exact checkout manually from the project root:

```powershell
git clone https://github.com/princeton-nlp/ALCE.git .\third_party\ALCE
git -C .\third_party\ALCE checkout 246c476a4edfc564266b7346b6e29ef4861ae937
uv sync --extra official-eval
```

The original `eval.py --no_rouge` STR-EM/length path was verified on a synthetic fixture with no large model inference. Official AutoAIS (`--citations`) was not executed because full placement of its T5 XXL verifier on the required 6 GB CUDA GPU is unverified. The project's independent NLI proxy metrics are not official ALCE citation metrics.

The optional `RAGTruth/` source checkout is pinned to `c103204b9ce28d6bbad859304bf30de72b8ed8fe`, matching the downloaded dataset revision. Its [official baseline scoring code](https://github.com/ParticleMedia/RAGTruth/blob/main/baseline/predict_and_evaluate.py) computes case-level precision, recall and F1 from the presence of annotated spans and predicted hallucinations. The project reproduces that score formula for manually stored predictions without invoking the source script's asynchronous hosted-model inference. Project character- and word-overlap scores remain separately labeled proxies.
