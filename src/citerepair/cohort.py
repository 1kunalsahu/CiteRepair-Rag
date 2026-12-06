"""Predeclared source-disjoint ASQA final cohort; no model inference."""
from .storage import ROOT, read_json, write_json, file_digest


def source_ids(row):
    return {str(doc['source_id']) for doc in row['docs']}


def select_final(rows, excluded_prefix: int = 130, count: int = 50):
    if excluded_prefix < 0 or count < 1:
        raise ValueError('Invalid cohort bounds')
    blocked = set().union(*(source_ids(row) for row in rows[:excluded_prefix]))
    chosen = [row for row in rows[excluded_prefix:] if not (source_ids(row) & blocked)][:count]
    if len(chosen) != count:
        raise ValueError('Insufficient source-disjoint final questions')
    return {'protocol': 'asqa-final-source-disjoint-v1',
            'excluded_prefix': excluded_prefix, 'question_ids': [row['id'] for row in chosen],
            'count': count}


def validate(selection, rows):
    ids = selection['question_ids']
    if len(ids) != len(set(ids)) or len(ids) != selection['count']:
        raise ValueError('Duplicate or missing cohort question IDs')
    mapping = {row['id']: row for row in rows}
    if set(ids) - mapping.keys():
        raise ValueError('Cohort contains unknown question IDs')
    prefix = selection['excluded_prefix']
    blocked = set().union(*(source_ids(row) for row in rows[:prefix]))
    if any(source_ids(mapping[qid]) & blocked for qid in ids):
        raise ValueError('Final cohort overlaps development/legacy source IDs')
    if set(ids) & {row['id'] for row in rows[:prefix]}:
        raise ValueError('Final cohort overlaps development questions')
    return [mapping[qid] for qid in ids]


def write_default():
    path = ROOT / 'data/asqa.json'
    rows = read_json(path)
    selection = select_final(rows)
    selection['dataset_sha256'] = file_digest(path)
    output = ROOT / 'configs/cohorts/final-asqa-50.json'
    write_json(output, selection)
    return output
