# Dataset report

Primary ASQA and secondary ELI5 were normalized from the pinned [ALCE distribution](https://huggingface.co/datasets/princeton-nlp/ALCE-data). ASQA uses its supplied GTR top-100 candidate pool; ELI5 uses its supplied BM25 top-100 pool. Hybrid retrieval reranks within these pools and does not search all of Wikipedia. Normalized counts and SHA-256 values are recorded in the project data manifest; the loader validates them before use. [RAGTruth](https://github.com/ParticleMedia/RAGTruth) response and source JSONL files were downloaded and validated. Its official baseline case-level score formula is available for stored predictions; word-level overlap remains a project proxy because current predictions cover whole sentence spans.

Only one distinct ASQA ID has been used automatically; the persistent smoke budget records it. Its outputs are diagnostic. Calibration, development and held-out IDs must be disjoint.
