import re
import numpy as np
from rank_bm25 import BM25Okapi


def tokens(text):
    return re.findall(r'\w+', text.lower())


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def retrieve(question, docs, hf, cfg):
    texts = [(d['title'] + '\n' + d['text'])[:cfg['document_chars']] for d in docs]
    bm25 = BM25Okapi([tokens(t) or ['_'] for t in texts]).get_scores(tokens(question))
    sparse = np.argsort(-bm25, kind='stable').tolist()
    if cfg.get('retrieval_mode') == 'vanilla' or cfg['ablation'] == 'no_dense':
        fused = sparse
    else:
        embeddings = np.array(hf.embeddings([question] + texts))
        dense = np.argsort(-(embeddings[1:] @ embeddings[0]), kind='stable').tolist()
        fused = rrf([sparse, dense], cfg['rrf_k'])
    candidates = fused[:cfg['candidate_limit']]
    if cfg.get('retrieval_mode') != 'vanilla' and cfg['ablation'] != 'no_rerank':
        scores = hf.rerank([(question, texts[i]) for i in candidates])
        candidates = [i for _, i in sorted(zip(scores, candidates), key=lambda x: (-x[0], x[1]))]
    # IDs refer to the displayed evidence, with original source ID retained separately.
    return [{**docs[i], 'id': j + 1, 'text': texts[i]} for j, i in enumerate(candidates[:cfg['retrieval_k']])]
