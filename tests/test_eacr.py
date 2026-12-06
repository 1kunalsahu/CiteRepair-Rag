from types import SimpleNamespace
import pytest

from citerepair.eacr import classify_claim, validate_local_critic, local_critic, proposed_numeric_correction, recover_evidence, quoted_conflict_docs
from citerepair.experiments import run
from citerepair.claims import segment, render, strip_citations
from citerepair.evaluation import evaluate

CFG = {'entailment_threshold': .75, 'contradiction_threshold': .2,
       'contradiction_detection_threshold': .75, 'evaluator_model': 'synthetic-independent'}


def claim(text='Ada founded Atlas in 1991.'):
    return SimpleNamespace(text=text, atoms=[text], citations=[1])


def edge(doc, entailment, contradiction=0, conflicts=None, entities=None):
    return {'doc': doc, 'atom': 0, 'entailment': entailment, 'contradiction': contradiction,
            'factual_mismatch': 0, 'factual': {'conflicts': conflicts or [],
                                              'shared_entities': entities or []}}


def test_supported_wrong_citation_keeps_claim_text():
    docs = [{'id': 1, 'text': 'Irrelevant document.'},
            {'id': 2, 'text': 'Ada founded Atlas in 1991.'}]
    result = classify_claim(claim(), {'citations': [1]}, [edge(1, .01), edge(2, .99)], docs, CFG)
    assert result['state'] == 'SUPPORTED_WRONG_CITATION'
    assert result['supporting_docs'] == [2]
    assert classify_claim(claim(), {'citations': [2]}, [edge(1, .01), edge(2, .99)], docs, CFG)['state'] == 'SUPPORTED_WRONG_CITATION'


def test_unrelated_contradiction_is_insufficient_not_contradicted():
    docs = [{'id': 1, 'text': 'Something unrelated.'}]
    result = classify_claim(claim(), {'citations': [1]}, [edge(1, .01, .99)], docs, CFG)
    assert result['state'] == 'INSUFFICIENT_EVIDENCE'


def test_two_independent_explicit_conflicts_and_anchor_veto():
    docs = [{'id': 1, 'source_id': 'a', 'text': 'Ada founded Atlas in 1992.'},
            {'id': 2, 'source_id': 'b', 'text': 'In 1992, Ada founded Atlas.'}]
    edges = [edge(i, .01, .99, ['different_year'], ['ada']) for i in (1, 2)]
    assert classify_claim(claim(), {'citations': [1]}, edges, docs, CFG)['state'] == 'CONTRADICTED'
    docs.append({'id': 3, 'text': 'Ada founded Atlas in 1991.'})
    assert classify_claim(claim(), {'citations': [1]}, edges, docs, CFG)['state'] == 'UNCERTAIN'


def test_local_critic_quote_must_be_verbatim_and_source_known():
    docs = [{'id': 1, 'text': 'Ada founded Atlas in 1991.'}]
    valid = {'state': 'SUPPORTED_WRONG_CITATION',
             'evidence': [{'doc': 1, 'quote': 'Ada founded Atlas in 1991.'}]}
    assert validate_local_critic(valid, docs)['evidence'][0]['source_start'] == 0
    with pytest.raises(ValueError, match='recoverable'):
        validate_local_critic({'state': 'SUPPORTED_WRONG_CITATION',
                               'evidence': [{'doc': 1, 'quote': 'Ada founded Atlas in 1992.'}]}, docs)


def test_edit_variants_require_explicit_manual_critic_mode():
    with pytest.raises(ValueError, match='manual non-smoke'):
        run({}, methods=['EACR_CITATION'], run_mode='smoke')
    with pytest.raises(ValueError, match=r'citation\+critic'):
        run({}, methods=['EACR_FULL'], run_mode='pilot', manual=True)


def test_abstention_and_unresolved_coreference_are_not_false_claims():
    docs = [{'id': 1, 'text': 'Ada founded Atlas.'}]
    assert classify_claim(claim('There is insufficient evidence to determine the founder.'),
                          {'citations': []}, [], docs, CFG)['state'] == 'NON_FACTUAL_OR_ABSTENTION'
    assert classify_claim(claim('She founded Atlas.'),
                          {'citations': []}, [], docs, CFG)['state'] == 'UNCERTAIN'


def test_local_critic_requires_structured_verbatim_evidence():
    class FakeLLM:
        def chat(self, prompt, schema, purpose):
            assert purpose == 'eacr_local_critic'
            assert 'Current citations' in prompt
            assert schema['properties']['state']['enum']
            return '{"state":"SUPPORTED_WRONG_CITATION","evidence":[{"doc":1,"span_id":1,"quote":"Ada founded Atlas in 1991."}]}'

    item = SimpleNamespace(text='Ada founded Atlas in 1991.', atoms=['Ada founded Atlas in 1991.'], citations=[2])
    result = local_critic(item, [{'id': 1, 'title': 'Atlas', 'text': 'Ada founded Atlas in 1991.'}], FakeLLM())
    assert result['verdict']['state'] == 'SUPPORTED_WRONG_CITATION'
    assert result['selected_spans'][0]['selection']['text'] == 'Ada founded Atlas in 1991.'
    assert result['verdict']['evidence'][0]['source_quote'] == 'Ada founded Atlas in 1991.'


def test_quote_recovery_allows_only_whitespace_and_unicode_normalization():
    source = 'Anaï s Nin wrote Delta of Venus.\n  It was published later.'
    docs = [{'id': 1, 'text': source}]
    spans = [{'span_id': 1, 'doc': 1, 'selection': {'start': 0, 'end': len(source)}}]
    value = {'state': 'SUPPORTED_WRONG_CITATION', 'evidence': [
        {'doc': 1, 'span_id': 1, 'quote': 'Anaï s Nin wrote Delta of Venus.  It was published later.'}]}
    verified = validate_local_critic(value, docs, spans)['evidence'][0]
    assert source[verified['source_start']:verified['source_end']] == verified['source_quote']
    assert verified['source_quote'] == source
    with pytest.raises(ValueError, match='recoverable'):
        validate_local_critic({'state': 'SUPPORTED_WRONG_CITATION', 'evidence': [
            {'doc': 1, 'span_id': 1, 'quote': 'Anaï s Nin wrote Delta of Venus. It was published early.'}]}, docs, spans)
    with pytest.raises(ValueError, match='span ID'):
        validate_local_critic({'state': 'SUPPORTED_WRONG_CITATION', 'evidence': [
            {'doc': 1, 'span_id': 2, 'quote': source}]}, docs, spans)


def test_malformed_critic_quote_retries_then_abstains_without_edit():
    class FakeLLM:
        calls = 0
        def chat(self, prompt, schema, purpose):
            self.calls += 1
            return '{"state":"CONTRADICTED","evidence":[{"doc":1,"span_id":1,"quote":"Ada founded Atlas in the. 1992"}]}'

    llm = FakeLLM()
    item = claim()
    result = local_critic(item, [{'id': 1, 'text': 'Ada founded Atlas in 1992.'}], llm)
    assert llm.calls == 2
    assert result['verdict'] == {'state': 'UNCERTAIN', 'evidence': []}
    assert len(result['invalid_attempts']) == 2
    assert result['fallback_reason'] == 'unverifiable_local_critic_quote'


def test_second_structured_attempt_recovers_exact_source_offsets():
    class FakeLLM:
        calls = 0
        def chat(self, prompt, schema, purpose):
            self.calls += 1
            quote = 'Ada founded Atlas in the. 1992' if self.calls == 1 else 'Ada founded Atlas in 1992.'
            return '{"state":"CONTRADICTED","evidence":[{"doc":1,"span_id":1,"quote":"' + quote + '"}]}'

    result = local_critic(claim(), [{'id': 1, 'text': 'Ada founded Atlas in 1992.'}], FakeLLM())
    assert result['attempts'] == 2
    assert len(result['invalid_attempts']) == 1
    assert result['verdict']['evidence'][0]['source_quote'] == 'Ada founded Atlas in 1992.'


def test_claim_specific_recovery_and_corrobated_minimal_correction():
    original = segment('Ada founded Atlas in 1991. [1]')[0]
    docs = [{'id': 1, 'source_id': 'a', 'text': 'Ada founded Atlas in 1992.'},
            {'id': 2, 'source_id': 'b', 'text': 'Ada founded Atlas in 1992. An unrelated sentence.'}]
    edges = [edge(i, .01, .99, ['same-entity-relation-different-number'], ['ada']) for i in (1, 2)]
    recovered = recover_evidence(original, edges, docs, CFG)
    assert [item['doc'] for item in recovered] == [1, 2]
    state = classify_claim(original, {'citations': [1]}, edges, docs, CFG)
    local = {'verdict': {'state': 'CONTRADICTED', 'evidence': [
        {'doc': 1, 'quote': docs[0]['text']}, {'doc': 2, 'quote': 'Ada founded Atlas in 1992.'}]}}
    proposal = proposed_numeric_correction(original, state, local, docs)
    assert proposal['text'] == 'Ada founded Atlas in 1992.'
    local['verdict']['evidence'][1]['quote'] = 'An unrelated sentence.'
    assert quoted_conflict_docs(original, state, local, docs) == {1}
    assert proposed_numeric_correction(original, state, local, docs) is None
    local['verdict']['evidence'][1]['quote'] = 'Ada founded Atlas in 1992.'
    decision = {'citations': [1, 2], 'replacement_claim': proposal['text']}
    final = render('Ada founded Atlas in 1991. [1]', [original], [decision])
    assert strip_citations(final).strip() == proposal['text']
    assert '[1][2]' in final
    docs[1]['text'] = 'Ada founded Atlas in 1993.'
    assert proposed_numeric_correction(original, state, local, docs) is None


def test_supported_claim_exact_preservation_and_removal_guard():
    answer = 'Ada founded Atlas in 1991. [1] Bob wrote Beta. [2]'
    claims = segment(answer)
    decisions = [{'citations': [2], 'remove_claim': False},
                 {'citations': [2], 'remove_claim': True}]
    final = render(answer, claims, decisions, True, 'remove')
    assert claims[0].text in final
    assert claims[1].text not in final
    decisions[1]['remove_claim'] = False
    assert strip_citations(render(answer, claims, decisions)) == strip_citations(answer)


def test_corrected_claim_metrics_require_fresh_independent_probabilities():
    original = segment('Ada founded Atlas in 1991. [1]')[0]
    changed = segment('Ada founded Atlas in 1992. [1]')[0]
    docs = [{'id': 1, 'text': 'Ada founded Atlas in 1992.'}]
    decision = [{'citations': [1], 'replacement_claim': changed.text}]
    old = [{'entailment': .01, 'contradiction': .98, 'neutral': .01}]
    fresh = [{'entailment': .98, 'contradiction': .01, 'neutral': .01}]
    old_score = evaluate(original.source, changed.source, [original], decision, docs, old, CFG)
    new_score = evaluate(original.source, changed.source, [changed], decision, docs, fresh, CFG)
    assert old_score['faithfulness'] == 0
    assert new_score['faithfulness'] == 1
    assert new_score['citation_f1'] == 1
