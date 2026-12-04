# Baseline comparison map

| Master label | Project configuration | Status |
| --- | --- | --- |
| B0 original answer | UNCHANGED | Exact stored draft and original citations |
| B1 vanilla RAG | Vanilla sparse retrieval, UNCHANGED | Local configuration |
| B2 hybrid RAG | Default hybrid retrieval, UNCHANGED | Local configuration |
| B3 CriticRAG deletion | CRITIC_DELETE_INSPIRED | Inspired, not exact |
| B4 keyword repair | KEYWORD_TOP1 | Local token-overlap selector |
| B5 semantic repair | SCR or SEMANTIC_TOP1 | Local semantic selector |
| B6 CiteFix keyword + semantic | KEYWORD_SEMANTIC_INSPIRED | Inspired, not exact |
| B7 BERTScore repair | BERTSCORE_INSPIRED | Contextual token alignment; not exact settings |
| B8 local LLM repair | LLM_SELECT_INSPIRED | Qwen JSON citation selection |
| B9 ALCE post-hoc | ALCE_POSTHOC_INSPIRED | TF-IDF inspired; not exact source script |
| M1, M2, M3 | NCR, CECR, MEGCR | Independently callable methods |
| P1, P2, P3 | SCCR_LITE, SCCR_FULL, SCCR_FULL with critic | Proposed configurations |

Post-generation selectors within a run share the initial draft and displayed evidence. Retrieval variants require separate runs because the generation context changes. No inspired baseline is represented as a reproduction of the published system. Commands are in the [execution guide](../experiments/EXPERIMENT_EXECUTION_GUIDE.md).

The pinned [ALCE post-hoc script](https://github.com/princeton-nlp/ALCE/blob/main/post_hoc_cite.py) primarily adds citations to uncited sentences (or overwrites with a flag), while this project's B9-inspired selector evaluates every extracted claim and does not reproduce that output formatting. Exact ALCE post-hoc execution, when needed for a published comparison, should use the inspected source in a compatible environment and label retrieval/model settings explicitly. CiteFix and CriticRAG-inspired variants likewise need source-protocol verification before any reproduction claim.
