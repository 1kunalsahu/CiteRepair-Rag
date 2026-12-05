import copy
import pytest
from citerepair.claims import segment, citation_ids, strip_citations, render, Claim, safe_atoms
from citerepair.repair import select, minimal_set, METHODS, contrastive_edges, factual_mismatch, verify_joint_selection
from citerepair.evaluation import evaluate, ratio
from citerepair.experiments import enforce, reserve_smoke
from citerepair.retrieval import rrf
from citerepair.storage import ROOT, read_json, write_json, Cache

@pytest.fixture
def cfg():
    return read_json(ROOT / 'configs/default.json')


@pytest.fixture
def edges():
    return [
        {'atom': 0, 'doc': 1, 'similarity': .8, 'entailment': .98, 'contradiction': .01, 'neutral': .01},
        {'atom': 0, 'doc': 2, 'similarity': .7, 'entailment': .05, 'contradiction': .9, 'neutral': .05},
    ]


@pytest.mark.parametrize('text', ['Paris is in France [2]. London is in England [1].', 'Paris is in France.[2]\nLondon is in England.[1]', 'A fact [1, 2]; another [3].', 'No citations here.'])
def test_exact_render(text):
    claims = segment(text)
    decisions = [{'citations': [4], 'unsupported': False} for _ in claims]
    final = render(text, claims, decisions)
    assert strip_citations(final) == strip_citations(text)
    assert citation_ids(final) == [4]


def test_grouped_citations():
    assert citation_ids('Claim [1, 2][3][1].') == [1, 2, 3]


def test_atomic_extraction_rejects_lost_numeric_detail():
    source = 'Fontaine scored 13 goals in 1958.'
    assert safe_atoms(source, ['Fontaine scored 13 goals.']) == ([source], True)
    assert safe_atoms(source, ['Fontaine scored 13 goals in 1958.']) == ([source], False)
    assert safe_atoms(source, ['Fontaine', 'scored', '13']) == ([source], True)


@pytest.mark.parametrize('method', METHODS)
def test_methods_repair_mismatch(method, edges, cfg):
    claim = segment('Paris is in France [2].')[0]
    decision = select(method, claim, edges, cfg)
    assert decision['citations'] == [1]
    assert decision['changed']


def test_sccr_keeps_valid(edges, cfg):
    claim = segment('Paris is in France [1].')[0]
    assert select('SCCR', claim, edges, cfg)['reason'] == 'preserve_valid_citations'


def test_no_laundering_on_neutral(edges, cfg):
    for e in edges:
        e.update(entailment=.1, contradiction=.1, neutral=.8)
    result = select('SCCR', segment('Paris is on Mars [2].')[0], edges, cfg)
    assert result['unsupported'] and not result['changed']


def test_graph_needs_two_sources(edges, cfg):
    extra = copy.deepcopy(edges)
    for e in extra:
        e['atom'] = 1
        e['doc'] = 3 - e['doc']
    assert minimal_set(edges + extra, 2, cfg) == [1, 2]
    cfg['max_citations'] = 1
    assert minimal_set(edges + extra, 2, cfg) == []


def test_critic_remove_preserves_other_claims():
    answer = 'Supported [1]. Unsupported [2].'
    claims = segment(answer)
    decisions = [{'citations': [1], 'unsupported': False}, {'citations': [2], 'unsupported': True, 'remove_claim': True}]
    final = render(answer, claims, decisions, True, 'remove')
    assert 'Supported [1].' in final and 'Unsupported' not in final
    assert render(answer, claims, decisions, True, 'flag') == answer


@pytest.mark.parametrize('mode,dataset,count,manual', [('pilot','asqa',1,False), ('benchmark','asqa',50,False), ('smoke','eli5',1,False), ('smoke','asqa',11,True), ('smoke','asqa',None,True)])
def test_execution_guards(mode, dataset, count, manual, cfg):
    with pytest.raises(ValueError):
        enforce(mode, dataset, count, manual, METHODS, cfg)


def test_smoke_ledger_survives_resume(tmp_path):
    reserve_smoke([{'id': str(i)} for i in range(10)], 'sha', tmp_path)
    reserve_smoke([{'id': '0'}], 'sha', tmp_path)
    with pytest.raises(ValueError):
        reserve_smoke([{'id': '11'}], 'sha', tmp_path)
    with pytest.raises(ValueError):
        reserve_smoke([{'id': '0'}], 'changed', tmp_path)


def test_metric_denominators(cfg):
    claim = segment('Paris is in France [2].')[0]
    docs = [{'id': 1}, {'id': 2}]
    p = [{'entailment': .99, 'contradiction': .0}, {'entailment': .0, 'contradiction': .99}]
    decisions = [{'citations': [1], 'unsupported': False}]
    final = render(claim.source, [claim], decisions)
    m = evaluate(claim.source, final, [claim], decisions, docs, p, cfg)
    assert m['citation_precision'] == m['citation_recall'] == m['repair_success_rate'] == 1
    assert m['exact_text_preservation'] == 1
    assert m['false_repair_rate'] is None
    assert m['invalid_citation_rate'] == 0
    assert m['repair_coverage'] == 1
    assert m['citation_laundering_rate'] is None
    assert ratio(0, 0) is None


def test_invalid_citation_and_undefined_gold_metrics(cfg):
    claim = segment('Paris is in France [99].')[0]
    docs = [{'id': 1}]
    p = [{'entailment': .99, 'contradiction': .0}]
    decision = [{'citations': [99], 'unsupported': False, 'changed': False, 'reason': 'abstain'}]
    m = evaluate(claim.source, claim.source, [claim], decision, docs, p, cfg)
    assert m['invalid_citation_rate'] == 1
    assert m['incorrect_attribution_rate'] == 1
    assert m['detection_metrics'] is None
    assert m['official_alce_metrics'] is None


def test_rrf_combines_rankings():
    assert rrf([[0, 1, 2], [1, 2, 0]])[0] == 1


def test_invalid_method(cfg, edges):
    with pytest.raises(ValueError):
        select('fake', segment('A [1].')[0], edges, cfg)


def test_sccr_rejects_invalid_reference_without_rewriting_claim(cfg, edges):
    claim = segment('Paris is in France [99].')[0]
    decision = select('SCCR', claim, edges, cfg)
    assert decision['citations'] == [1]
    assert strip_citations(render(claim.source, [claim], [decision])) == strip_citations(claim.source)


def test_factual_mismatch_penalizes_numbers_and_negation(cfg, edges):
    assert factual_mismatch('The event occurred in 1958.', 'The event occurred in 1958.') == 0
    assert factual_mismatch('The event occurred in 1958.', 'The event occurred in 1962.') > 0
    assert factual_mismatch('The event did not occur.', 'The event occurred.') > 0
    positive, negative = [dict(e) for e in edges]
    positive['factual_mismatch'] = 1
    negative['factual_mismatch'] = 0
    assert contrastive_edges([positive, negative], cfg)[0]['contrastive_score'] < contrastive_edges(edges, cfg)[0]['contrastive_score']


def test_joint_evidence_rejects_unverified_multi_source_repair(cfg):
    class FakeHF:
        def classify(self, pairs, model):
            assert model == cfg['nli_model'] and len(pairs) == 1
            return [{'entailment': .2, 'contradiction': .1, 'neutral': .7}]
    claim = segment('A and B are true [3].')[0]
    decision = {'citations': [1, 2], 'changed': True, 'unsupported': False, 'reason': 'minimum_evidence_cover'}
    result = verify_joint_selection(decision, claim, [{'id': 1, 'text': 'A is true.'}, {'id': 2, 'text': 'B is true.'}, {'id': 3, 'text': 'Unknown.'}], FakeHF(), cfg)
    assert result['citations'] == [3]
    assert result['reason'] == 'defer_joint_evidence_unverified'
    assert result['joint_evidence_verified'] is False
