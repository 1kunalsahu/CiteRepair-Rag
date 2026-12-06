from citerepair.factual import focused_nli_premise
from citerepair.ragtruth_dev import select_development


def test_focused_span_keeps_short_exact_evidence_and_title():
    doc = {'title': 'Minnehaha Academy', 'text':
           'It was founded many years ago. It is located in the Cooper and Hiawatha neighborhoods on West River Parkway. Its campus later moved.'}
    result = focused_nli_premise(
        'Minnehaha Academy is located in the Cooper and Hiawatha neighborhoods on West River Parkway.', doc)
    assert result['premise'].startswith('Minnehaha Academy. It is located')
    assert 'later moved' not in result['premise']


def test_ragtruth_development_strata_never_read_test_or_repeat_sources():
    rows = []
    for group in range(4):
        for index in range(2):
            labels = ([] if group == 0 else
                      [{'label_type': 'Evident Baseless Info', 'implicit_true': False}] if group == 1 else
                      [{'label_type': 'Evident Conflict', 'implicit_true': False}] if group == 2 else
                      [{'label_type': 'Subtle Baseless Info', 'implicit_true': True}])
            rows.append({'id': f'{group}-{index}', 'source_id': f's{group}-{index}',
                         'split': 'train', 'labels': labels})
    rows.append({'id': 'test', 'source_id': 'heldout', 'split': 'test', 'labels': []})
    selected = select_development(rows, per_group=2)
    assert len(selected) == 8
    assert all(row['split'] == 'train' for row in selected)
    assert len({row['source_id'] for row in selected}) == 8
