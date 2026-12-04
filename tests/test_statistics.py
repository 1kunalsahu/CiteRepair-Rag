import pytest

from citerepair.statistics import paired_difference, holm, analyze
from citerepair.storage import read_json, write_json


def test_question_level_paired_statistics_and_holm():
    result = paired_difference([0, 0, 0, 0], [1, 1, 1, 1], draws=500, seed=7)
    assert result['n_questions'] == 4
    assert result['mean_difference'] == 1
    assert result['bootstrap_95_ci'] == [1, 1]
    assert holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])


def test_statistics_refuses_smoke_and_uses_paired_questions(tmp_path):
    folder = tmp_path / 'results' / 'synthetic'
    write_json(folder / 'manifest.json', {'run_mode': 'smoke', 'methods': ['A', 'B']})
    write_json(folder / 'checkpoint.json', {'status': 'complete', 'completed': {'q1': 'x', 'q2': 'y'}})
    for index in range(2):
        write_json(folder / 'questions' / f'{index}.json', {'outputs': {
            'A': {'metrics': {'citation_f1': .1}}, 'B': {'metrics': {'citation_f1': .9}}}})
    with pytest.raises(ValueError, match='manually initiated'):
        analyze('synthetic', 'citation_f1', 100, root=tmp_path)
    write_json(folder / 'manifest.json', {'run_mode': 'benchmark', 'methods': ['A', 'B']})
    result = read_json(analyze('synthetic', 'citation_f1', 100, root=tmp_path))
    assert result['comparisons'][0]['mean_difference'] == pytest.approx(.8)
