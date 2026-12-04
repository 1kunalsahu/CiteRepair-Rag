from citerepair.claims import segment, render, strip_citations
from citerepair.repair import select, minimal_set, contrastive_edges
from citerepair.storage import ROOT, read_json, write_json


def config():
    return read_json(ROOT / 'configs/default.json')


def edge(doc, atom=0, entailment=.98, contradiction=.01, similarity=.8, factual=None):
    return {'doc': doc, 'atom': atom, 'entailment': entailment, 'contradiction': contradiction,
            'neutral': max(0, 1 - entailment - contradiction), 'similarity': similarity,
            'factual_mismatch': 0, 'factual': factual or {'conflicts': []}}


def test_selective_add_keep_and_invalid_removal():
    cfg = config()
    edges = [edge(1), edge(2, entailment=.05, contradiction=.9, similarity=.7)]
    assert select('SCCR', segment('Paris is in France.')[0], edges, cfg)['action'] == 'ADD_CITATION'
    assert select('SCCR', segment('Paris is in France [1].')[0], edges, cfg)['action'] == 'KEEP_CITATION'
    invalid = select('SCCR', segment('Paris is in France [99].')[0], edges, cfg)
    assert invalid['citations'] == [1] and invalid['action'] == 'REPLACE_CITATION'


def test_abstention_prevents_laundering_and_preserves_claim():
    cfg = config()
    cfg['selective_threshold'] = .999
    claim = segment('Paris is in France [2].')[0]
    edges = [edge(1), edge(2, entailment=.1, contradiction=.1, similarity=.7)]
    result = select('SCCR', claim, edges, cfg)
    assert result['action'] == 'DEFER_UNCERTAIN_REPAIR'
    assert result['citations'] == [2]
    assert strip_citations(render(claim.source, [claim], [result])) == strip_citations(claim.source)
    neutral = [edge(1, entailment=.1, contradiction=.1)]
    unsupported = select('SCCR', segment('Unverified claim.')[0], neutral, cfg)
    assert unsupported['action'] == 'FLAG_UNSUPPORTED_CLAIM' and not unsupported['citations']


def test_explicit_contradiction_is_flagged_without_repair():
    cfg = config()
    conflict = {'conflicts': ['same-entity-relation-different-date'],
                'shared_entities': ['acme'], 'shared_relations': ['release']}
    result = select('SCCR', segment('Acme first released Atlas in 1991 [1].')[0],
                    [edge(1, entailment=.95, factual=conflict)], cfg)
    assert result['evidence_status'] == 'contradicted'
    assert result['action'] == 'FLAG_CONTRADICTED_CLAIM'
    assert result['citations'] == [1]


def test_hard_negative_and_multi_source_cover():
    cfg = config()
    edges = [edge(1, atom=0), edge(2, atom=0, entailment=.02, contradiction=.95, similarity=.95),
             edge(3, atom=1), edge(2, atom=1, entailment=.02, contradiction=.95, similarity=.95)]
    assert {e['doc'] for e in contrastive_edges(edges, cfg)} == {1, 3}
    assert minimal_set(edges, 2, cfg) == [1, 3]


def test_contrast_requires_actual_negative_or_validated_perturbation():
    cfg = config()
    positive = edge(1)
    assert contrastive_edges([positive], cfg) == []
    assert len(contrastive_edges([{**positive, 'perturbation_margin': .5}], cfg)) == 1
    cfg['ablation'] = 'evidence_contrast_only'
    assert contrastive_edges([{**positive, 'perturbation_margin': .5}], cfg) == []


def test_calibration_can_abstain_without_test_label_leak(tmp_path):
    cfg = config()
    path = tmp_path / 'calibration.json'
    write_json(path, {'x': [0, 1], 'y': [0, .5], 'question_ids': ['held-out']})
    cfg['calibration'] = str(path)
    result = select('SCCR', segment('Paris is in France [2].')[0],
                    [edge(1), edge(2, entailment=.01, contradiction=.9)], cfg)
    assert result['calibrated']
    assert result['reason'] == 'selective_abstention'


def test_ungated_keyword_and_tfidf_baselines_are_distinct_from_verified_sccr():
    cfg = config()
    claim = segment('Acme founded Atlas in 1991 [2].')[0]
    wrong = {**edge(2, entailment=.01, contradiction=.95), 'keyword_score': .9, 'tfidf_score': .8}
    right = {**edge(1), 'keyword_score': .5, 'tfidf_score': .4}
    assert select('KEYWORD_TOP1', claim, [right, wrong], cfg)['citations'] == [2]
    assert select('ALCE_POSTHOC_INSPIRED', claim, [right, wrong], cfg)['citations'] == [2]
    assert select('SCCR', claim, [right, wrong], cfg)['citations'] == [1]
    aligned_wrong = {**wrong, 'bertscore_score': .95}
    aligned_right = {**right, 'bertscore_score': .75}
    assert select('BERTSCORE_INSPIRED', claim, [aligned_right, aligned_wrong], cfg)['citations'] == [2]
    assert select('CRITIC_DELETE_INSPIRED', claim, [right, wrong], cfg)['citations'] == [2]
