"""Synthetic regressions for the four benchmark-v6 execution failures."""
from types import SimpleNamespace

from citerepair.claims import render, segment, strip_citations
from citerepair.factual import joint_nli_premise
from citerepair.repair import verify_joint_selection
from citerepair.critic_experimental import apply_experimental
from citerepair.critic_experimental import calibrate_from_development
from citerepair.storage import write_json, digest, file_digest
import pytest


class WordTokenizer:
    def __call__(self, premise, claim, truncation=False):
        assert truncation is False
        return {'input_ids': list(range(len((premise + ' ' + claim).split()) + 3))}


def test_new_citation_before_sentence_leading_citation_preserves_exact_text():
    for answer in (
        'The source does not establish the answer. [1] states another fact.',
        'The evidence does not specify the player in 2017. [1] mentions a different season.',
        'The question refers to a province. [1] states its chief minister.',
    ):
        claims = segment(answer)
        decisions = [{'citations': [2] if i == 0 else claim.citations}
                     for i, claim in enumerate(claims)]
        final = render(answer, claims, decisions)
        assert strip_citations(final) == strip_citations(answer)
        assert '[2]. [1]' in final


def test_dotted_abbreviations_do_not_split_factual_claims():
    answer = 'The question about m. p refers to a province. [1] says a U.S. state was formed.'
    claims = segment(answer)
    assert len(claims) == 2
    assert 'm. p' in claims[0].text
    assert 'U.S. state' in claims[1].text


def test_serial_citation_conjunction_is_removed_as_one_group():
    answer = '[1], [2], [3], [4], and [5] describe Alabama history.'
    assert strip_citations(answer) == ' describe Alabama history.'
    claim = segment(answer)[0]
    assert claim.text == 'describe Alabama history.'
    assert strip_citations(render(answer, [claim], [{'citations': [2]}])) == strip_citations(answer)


def test_joint_evidence_uses_complete_token_counted_spans():
    docs = [{'id': 1, 'title': 'Person A', 'text': ('Filler words ' * 280) + '. Person A lived 117 years.'},
            {'id': 2, 'title': 'Record', 'text': ('Other words ' * 280) + '. Record confirms 117 years.'}]
    selection = joint_nli_premise('Person A lived 117 years', docs, WordTokenizer(), 512)
    assert selection['available'] and selection['coverage_complete']
    assert selection['tokens'] <= 512
    assert len(selection['spans']) == 2
    assert '117 years' in selection['premise']
    assert all(d['text'][s['start']:s['end']].strip() in selection['premise']
               for d, s in zip(docs, selection['spans']))
    assert all(s['start'] > 0 for s in selection['spans'])


def test_joint_evidence_defers_when_relevant_claim_term_would_be_omitted(monkeypatch):
    from citerepair import models
    monkeypatch.setattr(models, 'nli_tokenizer', lambda name: WordTokenizer())
    docs = [{'id': 1, 'title': 'A', 'text': ('Filler ' * 520) + ' Alpha happened.'},
            {'id': 2, 'title': 'B', 'text': 'Beta happened.'}]
    claim = SimpleNamespace(text='Alpha and Beta happened', citations=[1, 2])
    decision = {'citations': [1, 2], 'changed': False}
    class NeverInfer:
        def classify(self, *args):
            raise AssertionError('Incomplete evidence must not reach NLI')
    result = verify_joint_selection(decision, claim, docs, NeverInfer(), {'nli_model': 'synthetic'})
    assert result['joint_evidence_verified'] is False
    assert result['joint_evidence_selection']['available'] is False or not result['joint_evidence_selection']['coverage_complete']


def test_experimental_critic_preserves_uncertain_and_supported(monkeypatch):
    from citerepair import critic_experimental
    monkeypatch.setattr(critic_experimental, 'nli_tokenizer', lambda name: WordTokenizer())
    claims = [SimpleNamespace(text='Alpha was founded in 1900.', atoms=['Alpha was founded in 1900.']),
              SimpleNamespace(text='Beta was founded in 1901.', atoms=['Beta was founded in 1901.'])]
    decisions = [{'evidence_status': 'supported'}, {'evidence_status': 'insufficient'}]
    edges = [[{'entailment': .95, 'contradiction': .01}],
             [{'entailment': .05, 'contradiction': .05}]]
    docs = [{'id': 1, 'title': 'Alpha', 'text': 'Alpha was founded in 1900.'},
            {'id': 2, 'title': 'Beta', 'text': 'Beta was founded in 1901.'}]
    class Hf:
        def classify(self, pairs, model):
            return [{'entailment': .9, 'contradiction': .01, 'neutral': .09} for _ in pairs]
    cfg = {'critic_action': 'flag', 'nli_model': 'synthetic', 'entailment_threshold': .75,
           'contradiction_threshold': .2, 'contradiction_detection_threshold': .75,
           'critic_calibration': None}
    output = apply_experimental(claims, decisions, edges, docs, Hf(), cfg)
    assert all(not d['remove_claim'] for d in output)
    assert output[0]['critic']['category'] == 'supported'
    assert output[1]['critic']['category'] == 'uncertain' or output[1]['critic']['category'] == 'supported_after_recovery'


def test_critic_calibration_uses_all_human_dev_labels_and_zero_observed_false_removals(tmp_path):
    run = tmp_path / 'results' / 'dev'
    write_json(run / 'manifest.json', {'methods': ['SCCR_CRITIC_EXPERIMENTAL'], 'question_ids': ['q1']})
    row = {'initial': {'claims': [{'id': 0}, {'id': 1}, {'id': 2}]},
           'outputs': {'SCCR_CRITIC_EXPERIMENTAL': {'decisions': [
               {'critic': {'category': 'insufficient_evidence_in_pool', 'risk': .9}},
               {'critic': {'category': 'insufficient_evidence_in_pool', 'risk': .8}},
               {'critic': {'category': 'contradictory_evidence', 'risk': .3}}]}}}
    path = run / 'questions' / (digest('q1')[:20] + '.json')
    write_json(path, row)
    write_json(run / 'checkpoint.json', {'status': 'complete', 'completed': {'q1': file_digest(path)}})
    labels_path = tmp_path / 'labels.json'
    examples = [{'question_id': 'q1', 'claim_id': i, 'safe_to_remove': label}
                for i, label in enumerate([True, False, False])]
    write_json(labels_path, {'source_run_id': 'dev', 'human_adjudicated': True, 'examples': examples})
    output = tmp_path / 'calibration.json'
    result = calibrate_from_development('dev', labels_path, output, tmp_path)
    assert result['risk_threshold'] == .9
    assert result['candidate_labels'] == 3
    assert result['development_question_ids'] == ['q1']
    write_json(labels_path, {'source_run_id': 'dev', 'human_adjudicated': True, 'examples': examples[:-1]})
    with pytest.raises(ValueError, match='All and only'):
        calibrate_from_development('dev', labels_path, output, tmp_path)
