"""Manual scoring of stored RAGTruth predictions against pinned official labels."""
import json
import re
from pathlib import Path

from .storage import ROOT, read_json, write_json

SOURCE = 'https://github.com/ParticleMedia/RAGTruth/blob/main/baseline/predict_and_evaluate.py'


def rates(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'tp': tp, 'fp': fp, 'fn': fn}


def score(rows, predictions, source_task=None, split='test'):
    if split not in ('train', 'test'):
        raise ValueError('Unknown RAGTruth split')
    by_id = {str(row['id']): row for row in rows if row['split'] == split}
    if len({str(item['id']) for item in predictions}) != len(predictions):
        raise ValueError('Duplicate prediction ID')
    if not predictions or any(str(item['id']) not in by_id for item in predictions):
        raise ValueError(f'Predictions must cover known RAGTruth {split} IDs')
    groups = {'overall': []}
    for prediction in predictions:
        gold = by_id[str(prediction['id'])]
        task = (source_task or {}).get(str(gold['source_id']), 'unknown')
        groups.setdefault(task, []).append((gold, prediction))
        groups['overall'].append((gold, prediction))
    output = {}
    for task, cases in groups.items():
        tp = fp = fn = span_tp = span_fp = span_fn = char_tp = char_fp = char_fn = implicit_true = 0
        for gold, prediction in cases:
            gold_case = bool(gold['labels'])
            predicted_spans = [(claim['start'], claim['end']) for claim in prediction['claims']
                               if claim['predicted_hallucination']]
            pred_case = bool(predicted_spans)
            tp += gold_case and pred_case
            fp += not gold_case and pred_case
            fn += gold_case and not pred_case
            implicit_true += any(label.get('implicit_true') for label in gold['labels'])
            for match in re.finditer(r'\S+', gold['response']):
                start, end = match.span()
                actual = any(label['start'] < end and label['end'] > start for label in gold['labels'])
                detected = any(left < end and right > start for left, right in predicted_spans)
                span_tp += actual and detected
                span_fp += not actual and detected
                span_fn += actual and not detected
            for position in range(len(gold['response'])):
                actual = any(label['start'] <= position < label['end'] for label in gold['labels'])
                detected = any(left <= position < right for left, right in predicted_spans)
                char_tp += actual and detected
                char_fp += not actual and detected
                char_fn += actual and not detected
        output[task] = {'cases': len(cases), 'case_detection': rates(tp, fp, fn),
                        'word_overlap_proxy': rates(span_tp, span_fp, span_fn),
                        'character_overlap_proxy': rates(char_tp, char_fp, char_fn),
                        'implicit_true_cases': implicit_true}
    return {'official_case_protocol_source': SOURCE,
            'scope': 'case precision/recall/F1 follows official baseline formula on stored subset; '
                     'word-overlap is a project proxy, not official word-level model evaluation',
            'groups': output}


def run(prediction_file: Path, output_file: Path, root: Path = ROOT):
    predictions = read_json(prediction_file)
    with (root / 'data/ragtruth/response.jsonl').open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    with (root / 'data/ragtruth/source_info.jsonl').open(encoding='utf-8') as handle:
        tasks = {str(item['source_id']): item['task_type'] for item in (json.loads(line) for line in handle)}
    result = score(rows, predictions, tasks)
    result['prediction_file'] = str(prediction_file)
    result['test_split_size'] = sum(row['split'] == 'test' for row in rows)
    result['evaluated_cases'] = len(predictions)
    result['full_test_split'] = len(predictions) == result['test_split_size']
    write_json(output_file, result)
    return output_file
