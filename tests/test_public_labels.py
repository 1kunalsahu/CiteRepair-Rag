import json
from pathlib import Path

import pytest

from citerepair.public_labels import fever_index, ragtruth_index
from citerepair.public_protocol import page_lines, gold_pairs, calibrate_development


def write_lines(path, rows):
    path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')


def test_fever_gold_labels_and_sources(tmp_path):
    path = tmp_path / 'fever.jsonl'
    write_lines(path, [{'id': 1, 'label': 'SUPPORTS', 'claim': 'Ada wrote Atlas.',
                        'evidence': [[[1, 1, 'Atlas', 0]]]},
                       {'id': 2, 'label': 'NOT ENOUGH INFO', 'claim': 'Ada wrote Beta.',
                        'evidence': [[[2, None, None, None]]]}])
    index = fever_index(path)
    assert index['source_ids'] == {'Atlas'}
    assert index['labels'] == {'SUPPORTS': 1, 'NOT ENOUGH INFO': 1}
    with pytest.raises(ValueError):
        write_lines(path, [{'id': 1, 'label': 'SUPPORTS', 'claim': 'Ada wrote Atlas.',
                            'evidence': []}] * 2)
        fever_index(path)


def test_ragtruth_spans_stay_in_response_and_implicit_true_is_recorded(tmp_path):
    path = tmp_path / 'response.jsonl'
    row = {'id': '1', 'source_id': 's1', 'split': 'train', 'quality': 'good',
           'response': 'Ada wrote Atlas.',
           'labels': [{'start': 0, 'end': 3, 'text': 'Ada', 'implicit_true': True,
                       'label_type': 'Evident Baseless Info'}]}
    write_lines(path, [row])
    assert ragtruth_index(path)['counts']['implicit_true_spans'] == 1
    row['labels'][0]['end'] = 100
    write_lines(path, [row])
    with pytest.raises(ValueError, match='boundary'):
        ragtruth_index(path)


def test_fever_gold_sentence_and_no_nei_as_negative():
    rows = [{'id': 1, 'label': 'SUPPORTS', 'claim': 'Ada wrote Atlas.',
             'evidence': [[[0, 0, 'Atlas', 0]]]},
            {'id': 2, 'label': 'NOT ENOUGH INFO', 'claim': 'Ada wrote Beta.',
             'evidence': [[[0, None, None, None]]]}]
    pages = {'Atlas': page_lines('0\tAda wrote Atlas.\tOther_Page')}
    assert [row['claim_id'] for row in gold_pairs(rows, pages)] == [1]
    assert list(gold_pairs(rows, pages, {'Atlas'})) == []


def test_final_split_cannot_be_used_for_calibration(tmp_path):
    source = tmp_path / 'test.json'
    source.write_text(json.dumps({'protocol': 'fever-single-gold-sentence-nli-v1',
                                  'split': 'paper_test', 'records': []}), encoding='utf-8')
    with pytest.raises(ValueError, match='development'):
        calibrate_development(source, tmp_path / 'calibration.json')
