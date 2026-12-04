"""Synthetic integration tests: no network, GPU, or research dataset access."""
from dataclasses import asdict
import numpy as np
from citerepair.claims import segment, render, strip_citations
from citerepair.retrieval import retrieve
from citerepair.repair import build_features, select, METHODS
from citerepair.evaluation import evaluate
from citerepair.storage import ROOT, read_json, write_json, file_digest
from citerepair.analysis import corrupt


class FixtureModels:
    def embeddings(self, texts):
        return [[1., 0.] if 'Paris' in t else [0., 1.] for t in texts]

    def rerank(self, pairs):
        return [1. if 'Paris' in d else 0. for _, d in pairs]

    def classify(self, pairs, model_name=None):
        return [{'entailment': .98 if 'Paris' in d else .01, 'contradiction': .01 if 'Paris' in d else .98, 'neutral': .01} for d, _ in pairs]


def test_retrieve_repair_evaluate_store_resume(tmp_path):
    cfg = read_json(ROOT / 'configs/default.json')
    hf = FixtureModels()
    docs = [{'id': 1, 'title': 'France', 'text': 'Paris is in France.'}, {'id': 2, 'title': 'England', 'text': 'London is in England.'}]
    retrieved = retrieve('Paris', docs, hf, cfg)
    answer = 'Paris is in France [2].'
    claims = segment(answer)
    features = build_features(claims, retrieved, hf, cfg)
    independent = hf.classify([(d['text'], c.text) for c in claims for d in retrieved])
    for method in METHODS:
        decisions = [select(method, claims[0], features[0], cfg)]
        final = render(answer, claims, decisions)
        metrics = evaluate(answer, final, claims, decisions, retrieved, independent, cfg)
        assert metrics['citation_f1'] == 1
        assert strip_citations(answer) == strip_citations(final)
        path = tmp_path / (method + '.json')
        write_json(path, {'answer': final, 'metrics': metrics})
        checksum = file_digest(path)
        assert read_json(path)['metrics']['citation_f1'] == 1
        assert file_digest(path) == checksum


def test_controlled_corruption_requires_gold(tmp_path):
    source = tmp_path / 'gold.json'
    output = tmp_path / 'corrupted.json'
    write_json(source, [{'verified_supported': True, 'gold_citations': [1], 'answer': 'Paris is in France [1].', 'docs': [{'id': 1}, {'id': 2}]}])
    corrupt(source, output, 42)
    rows = read_json(output)
    assert len(rows) == 3
    assert all(strip_citations(r['corrupted_answer']) == strip_citations(r['answer']) for r in rows)
