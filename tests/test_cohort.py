import pytest

from citerepair.cohort import select_final, validate


def row(identifier, source):
    return {'id': identifier, 'docs': [{'id': 1, 'source_id': source}]}


def test_final_cohort_rejects_question_and_source_leakage():
    rows = [row('legacy', 'A'), row('dev', 'B'), row('overlap', 'B'),
            row('final1', 'C'), row('final2', 'D')]
    selection = select_final(rows, excluded_prefix=2, count=2)
    assert selection['question_ids'] == ['final1', 'final2']
    assert [item['id'] for item in validate(selection, rows)] == ['final1', 'final2']
    selection['question_ids'][0] = 'overlap'
    with pytest.raises(ValueError, match='overlaps'):
        validate(selection, rows)
