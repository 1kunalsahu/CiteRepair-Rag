"""Synthetic critic safety checks; no ASQA inference or evaluator-model decisions."""
from citerepair.claims import segment, render
from citerepair.critic import apply_safeguards, verdict, lexical_support_anchor
from citerepair.critic_experimental import apply_experimental
from citerepair.experiments import run
import pytest

CFG = {'contradiction_detection_threshold': .75}


def decision(status):
    return {'evidence_status': status, 'unsupported': status != 'supported', 'citations': [1]}


def test_explicit_virginia_evidence_vetoes_removal_despite_low_nli():
    claim = segment('Virginia has 34 state parks according to evidence [1] and [2].')[0]
    docs = [{'id': 1, 'source_id': 'a', 'text': 'Additionally, there are 34 Virginia state parks and 17 state forests.'},
            {'id': 2, 'source_id': 'b', 'text': 'There are 34 Virginia state parks.'}]
    result = verdict(claim, decision('insufficient'),
                     [{'doc': 1, 'contradiction': .001, 'factual': {'conflicts': []}}], docs, CFG)
    assert result['category'] == 'uncertain' and result['lexical_anchor_docs'] == [1, 2]
    assert not result['remove_candidate']


def test_low_entailment_or_single_contradiction_never_authorizes_removal():
    claim = segment('Ada founded Atlas in 1991 [1].')[0]
    docs = [{'id': 1, 'source_id': 'a', 'text': 'No account of Atlas founding.'}]
    assert verdict(claim, decision('insufficient'), [], docs, CFG)['category'] == 'insufficient_evidence'
    one = [{'doc': 1, 'contradiction': .98, 'factual': {'conflicts': ['different-date']}}]
    assert verdict(claim, decision('contradicted'), one, docs, CFG)['category'] == 'contradictory_evidence'


def test_two_distinct_explicit_conflicts_need_answer_completeness():
    answer = 'Ada founded Atlas in 1991 [1]. Bob designed the logo [3].'
    claims = segment(answer)
    docs = [{'id': 1, 'source_id': 'a', 'text': 'Ada founded Atlas in 1992.'},
            {'id': 2, 'source_id': 'b', 'text': 'Atlas was founded by Ada in 1992.'},
            {'id': 3, 'source_id': 'c', 'text': 'Bob designed the logo.'}]
    edges = [{'doc': i, 'contradiction': .98, 'factual': {'conflicts': ['different-date']}} for i in (1, 2)]
    decisions = apply_safeguards(claims, [decision('contradicted'), decision('supported')],
                                 [edges, []], docs, CFG)
    assert decisions[0]['critic']['category'] == 'confirmed_lack_of_support'
    assert decisions[0]['remove_claim'] and not decisions[1]['remove_claim']
    assert 'Bob designed the logo' in render(answer, claims, decisions, True, 'remove')
    assert not apply_safeguards(claims[:1], [decision('contradicted')], [edges], docs, CFG)[0]['remove_claim']


def test_conflicting_evidence_preserved_and_duplicate_source_not_corroboration():
    claim = segment('Ada founded Atlas in 1991 [1].')[0]
    docs = [{'id': 1, 'source_id': 'same', 'text': 'Ada founded Atlas in 1992.'},
            {'id': 2, 'source_id': 'same', 'text': 'Atlas was founded by Ada in 1992.'}]
    edges = [{'doc': i, 'contradiction': .99, 'factual': {'conflicts': ['different-date']}} for i in (1, 2)]
    assert verdict(claim, decision('conflicting'), edges, docs, CFG)['category'] == 'uncertain'
    assert verdict(claim, decision('contradicted'), edges, docs, CFG)['category'] == 'contradictory_evidence'


def test_unsupported_flag_alone_does_not_delete_claim():
    answer = 'Uncertain claim [1]. Supported claim [2].'
    claims = segment(answer)
    decisions = [{'citations': [1], 'unsupported': True}, {'citations': [2], 'unsupported': False}]
    assert render(answer, claims, decisions, True, 'remove') == answer


def test_integrated_comparison_requires_manual_pair_and_removal_mode():
    with pytest.raises(ValueError, match='SCCR_CRITIC requires'):
        run({'critic_action': 'remove'}, methods=['SCCR', 'SCCR_CRITIC'], run_mode='smoke')
    with pytest.raises(ValueError, match='SCCR_CRITIC requires'):
        run({'critic_action': 'flag'}, methods=['SCCR', 'SCCR_CRITIC'], run_mode='pilot', manual=True,
            operating_mode='citation+critic')


def test_support_anchor_normalizes_both_claim_and_source():
    claim = segment('Ethan Winters is drawn to a derelict plantation in Dulvey, Louisiana, by a message from his wife [3].')[0]
    doc = {'id': 3, 'text': 'In 2017, Ethan Winters is drawn to a derelict plantation in Dulvey, Louisiana, by a message from his wife, Mia.'}
    assert lexical_support_anchor(claim, doc)


def test_unrelated_high_nli_contradiction_cannot_trigger_removal(monkeypatch):
    monkeypatch.setattr('citerepair.critic_experimental.nli_tokenizer', lambda _: None)
    claim = segment('Ethan Winters is drawn to a derelict plantation in Dulvey, Louisiana, by a message from his wife [3].')[0]
    docs = [{'id': 1, 'text': 'The player controls Ethan Winters.'},
            {'id': 2, 'text': 'In 2017, Ethan Winters is drawn to a derelict plantation in Dulvey, Louisiana, by a message from his wife, Mia.'},
            {'id': 3, 'text': 'The series features action-oriented gameplay.'}]
    edges = [{'doc': 1, 'atom': 0, 'entailment': .01, 'contradiction': .01, 'factual': {'conflicts': [], 'shared_entities': []}},
             {'doc': 2, 'atom': 0, 'entailment': .0183, 'contradiction': .046, 'factual': {'conflicts': [], 'shared_entities': ['ethan winters']}},
             {'doc': 3, 'atom': 0, 'entailment': .0001, 'contradiction': .903, 'factual': {'conflicts': [], 'shared_entities': []}}]
    result = apply_experimental([claim], [decision('insufficient')], [edges], docs,
                                None, {'critic_action': 'flag', 'entailment_threshold': .75,
                                       'contradiction_threshold': .2,
                                       'contradiction_detection_threshold': .75,
                                       'nli_model': 'unused'})
    assert result[0]['critic']['category'] == 'uncertain'
    assert not result[0]['remove_claim']
