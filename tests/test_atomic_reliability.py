"""Synthetic atomic extraction and partial-report regressions."""
import json
import pytest
from citerepair.atomic import ExtractionError, extract, validate_extraction
from citerepair.claims import segment, render, strip_citations
from citerepair import analysis
from citerepair.storage import digest, file_digest, read_json, write_json, Cache


def parents():
    return segment('Ada wrote a paper and Bob reviewed it [1]. Carol edited it [2].')


def payload(ids=(0, 1)):
    atoms = {'0': ['Ada wrote a paper.', 'Bob reviewed it.'],
             '1': ['Carol edited it.']}
    return {'claims': [{'id': i, 'atoms': atoms.get(str(i), ['Unknown parent sentence.'])} for i in ids]}


def test_duplicate_parent_entries_merge_without_losing_atoms():
    data = {'claims': [{'id': 0, 'atoms': ['Ada wrote a paper.']},
                       {'id': 0, 'atoms': ['Bob reviewed it.']},
                       {'id': 1, 'atoms': ['Carol edited it.']}]}
    mapping, warnings = validate_extraction(data, parents())
    assert mapping[0] == ['Ada wrote a paper.', 'Bob reviewed it.']
    assert mapping[1] == ['Carol edited it.']
    assert any(w['reason'] == 'duplicate_parent_entries_merged' for w in warnings)


def test_real_failure_shape_preserves_number_via_sentence_fallback():
    claims = segment('Congress has majority support in 4 states: Punjab, Chhattisgarh, Rajasthan, and Madhya Pradesh [1]. '
                     'Congress shares power in Karnataka and Puducherry [2].')
    data = {'claims': [{'id': 0, 'atoms': [f'Congress has majority support in {state}.']}
                       for state in ('Punjab', 'Chhattisgarh', 'Rajasthan', 'Madhya Pradesh')] +
                      [{'id': 1, 'atoms': ['Congress shares power in Karnataka.']},
                       {'id': 1, 'atoms': ['Congress shares power in Puducherry.']}]}
    mapping, warnings = validate_extraction(data, claims)
    assert mapping[0] == [claims[0].text]  # the stated quantity 4 must not vanish
    assert len(mapping[1]) == 2
    assert any(w['reason'] == 'numeric_detail_mismatch_sentence_fallback' for w in warnings)


@pytest.mark.parametrize('bad,reason', [
    (payload((0,)), 'missing_parent_ids'),
    (payload((0, 3)), 'unknown_parent_id'),
    ({'claims': [{'id': 'zero', 'atoms': ['Ada wrote a paper.']}]}, 'invalid_parent_id'),
    ({'claims': []}, 'empty_extraction'),
    ({'other': []}, 'invalid_extraction_structure'),
    ({'claims': [{'id': 0, 'atoms': []}]}, 'invalid_atoms_for_parent'),
])
def test_invalid_parent_structures_rejected(bad, reason):
    with pytest.raises(ExtractionError, match=reason):
        validate_extraction(bad, parents())


def test_numeric_string_id_normalized_and_boolean_rejected():
    mapping, warnings = validate_extraction(payload(('0', '1')), parents())
    assert set(mapping) == {0, 1}
    assert sum(w['reason'] == 'string_id_normalized' for w in warnings) == 2
    with pytest.raises(ExtractionError, match='invalid_parent_id'):
        validate_extraction({'claims': [{'id': True, 'atoms': ['Ada wrote a paper.']}]}, parents())


class FakeLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
    def chat(self, prompt, schema, purpose):
        self.calls.append((prompt, purpose))
        return next(self.responses)


def test_malformed_json_retried_with_valid_response():
    llm = FakeLLM(['{bad', json.dumps(payload())])
    mapping, warnings, record = extract(llm, 'Extract', {}, parents())
    assert len(mapping[0]) == 2 and not warnings
    assert record['attempts'] == 2 and len(record['failures']) == 1
    assert 'Correction:' in llm.calls[1][0]


def test_empty_or_missing_retry_exhaustion_falls_back_all_parents():
    llm = FakeLLM([json.dumps({'claims': []}), json.dumps(payload((0,)))])
    claims = parents()
    mapping, warnings, record = extract(llm, 'Extract', {}, claims)
    assert mapping == {c.id: [c.text] for c in claims}
    assert len(warnings) == len(claims)
    assert record['fallback'] and len(record['failures']) == 2


def test_citations_and_original_claim_text_unchanged():
    answer = 'Ada wrote a paper and Bob reviewed it [1]. Carol edited it [2].'
    claims = segment(answer)
    mapping, _ = validate_extraction(payload(), claims)
    for claim in claims:
        claim.atoms = mapping[claim.id]
    unchanged = [{'citations': c.citations, 'unsupported': False} for c in claims]
    assert render(answer, claims, unchanged) == answer
    changed = [{'citations': [2], 'unsupported': False} for _ in claims]
    assert strip_citations(render(answer, claims, changed)) == strip_citations(answer)
    assert [c.id for c in claims] == [0, 1]


def test_new_relation_or_entity_causes_conservative_fallback():
    claims = segment('Ada wrote a paper [1].')
    data = {'claims': [{'id': 0, 'atoms': ['Ada edited a paper.']}]}
    mapping, warnings = validate_extraction(data, claims)
    assert mapping[0] == [claims[0].text]
    assert warnings[0]['reason'] == 'new_content_word_sentence_fallback'


def metric_counts():
    return {'evaluable_claims': 1, 'supported_kept': 1, 'unsupported_kept': 0,
            'contradicted_kept': 0, 'correct_citations': 1, 'citations': 1,
            'supported_cited': 1}


def test_partial_report_is_labeled_and_does_not_make_final_files(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, 'ROOT', tmp_path)
    run = tmp_path / 'results' / 'synthetic'
    run.mkdir(parents=True)
    cfg = {'critic_action': 'flag', 'evaluator_model': 'synthetic',
           'entailment_threshold': .75, 'contradiction_threshold': .2,
           'contradiction_detection_threshold': .75}
    manifest = {'question_ids': ['q1', 'q2'], 'methods': ['UNCHANGED', 'SCR'],
                'run_mode': 'pilot', 'config': cfg, 'hf_models': {'synthetic': {'revision': 'fixed'}}}
    write_json(run / 'manifest.json', manifest)
    result = {'id': 'q1', 'outputs': {m: {'metrics': {'counts': metric_counts()}}
                                     for m in manifest['methods']}}
    question = run / 'questions' / (digest('q1')[:20] + '.json')
    write_json(question, result)
    write_json(run / 'checkpoint.json', {'status': 'partial', 'completed': {'q1': file_digest(question)},
                                         'failed': {'q2': {'reason': 'synthetic'}}})
    destination = analysis.process_run('partial-report', 'synthetic', cfg)
    report = read_json(destination / 'primary_metrics.json')
    assert report['provenance']['coverage']['completed'] == 1
    assert report['provenance']['coverage']['failed_ids'] == ['q2']
    assert 'PARTIAL' in (destination / 'COVERAGE.md').read_text(encoding='utf-8')
    assert (destination / 'primary_metrics.csv').read_text(encoding='utf-8').splitlines()[0] == (
        'method,faithfulness,unsupported_claim_rate,citation_f1')
    assert not (run / 'primary_metrics.json').exists()
    with pytest.raises(ValueError, match='Only completed runs'):
        analysis.process_run('report', 'synthetic', cfg)
    write_json(question, {**result, 'id': 'tampered'})
    with pytest.raises(ValueError, match='hash mismatch'):
        analysis.process_run('partial-report', 'synthetic', cfg)


def test_cache_failure_not_stored_and_identity_change_misses(tmp_path, monkeypatch):
    from citerepair import storage
    monkeypatch.setattr(storage, 'ROOT', tmp_path)
    cache = Cache('generation')
    with pytest.raises(RuntimeError):
        cache.get_or_compute({'source_sha256': 'old'}, lambda: (_ for _ in ()).throw(RuntimeError('bad extraction')))
    assert not list((tmp_path / 'cache' / 'generation').glob('*.json'))
    assert cache.get_or_compute({'source_sha256': 'new'}, lambda: {'answer': 'safe'}) == {'answer': 'safe'}
