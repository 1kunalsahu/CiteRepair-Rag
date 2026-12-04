import pytest

from citerepair.alce_official import export, require_autoais_cuda_fit, run_str_em
from citerepair.storage import ROOT, read_json, write_json


def test_export_only_completed_manual_benchmark(tmp_path):
    run = tmp_path / 'results' / 'manual-fixture'
    write_json(run / 'manifest.json', {'run_mode': 'benchmark', 'dataset': 'asqa', 'methods': ['SCCR']})
    write_json(run / 'checkpoint.json', {'status': 'complete', 'completed': {'q1': 'hash'}})
    write_json(run / 'questions' / 'one.json', {
        'id': 'q1', 'question': 'Where is Paris?',
        'docs': [{'id': 1, 'title': 'Paris', 'text': 'Paris is in France.'}],
        'outputs': {'SCCR': {'answer': 'Paris is in France [1].'}}})
    references = {'q1': {'qa_pairs': [{'question': 'Where is Paris?', 'short_answers': ['France']}],
                         'reference': 'Paris is in France.'}}
    output = export('manual-fixture', tmp_path, references)['SCCR']
    row = read_json(output)['data'][0]
    assert row['output'] == 'Paris is in France [1].'
    assert row['docs'][0]['text'] == 'Paris is in France.'
    write_json(run / 'manifest.json', {'run_mode': 'smoke', 'dataset': 'asqa', 'methods': ['SCCR']})
    with pytest.raises(ValueError, match='manually initiated'):
        export('manual-fixture', tmp_path, references)


def test_official_autoais_not_silently_cpu_offloaded():
    with pytest.raises(RuntimeError, match='CPU offloading is forbidden'):
        require_autoais_cuda_fit()


def test_official_lightweight_evaluator_on_synthetic_input(tmp_path):
    checkout = ROOT / 'third_party' / 'ALCE'
    if not (checkout / 'eval.py').exists():
        pytest.skip('Pinned optional ALCE checkout unavailable')
    path = tmp_path / 'results' / 'fixture' / 'official-alce' / 'SCCR.json'
    write_json(path, {'config': {'source': 'https://github.com/princeton-nlp/ALCE/blob/main/eval.py'},
                      'data': [{'question': 'Where is Paris?', 'output': 'Paris is in France [1].',
                                'qa_pairs': [{'question': 'Where?', 'short_answers': ['France']}],
                                'docs': [{'title': 'Paris', 'text': 'Paris is in France.'}]}]})
    score = run_str_em(path, checkout, tmp_path)
    assert score['str_em'] == 100
    assert 'citation_rec' not in score
