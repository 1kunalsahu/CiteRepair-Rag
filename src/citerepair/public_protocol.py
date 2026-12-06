"""Manual FEVER verifier validation on authentic labeled evidence sentences.

Only single-sentence gold evidence sets are used in this narrow protocol.
NOT ENOUGH INFO is excluded because FEVER supplies no gold premise for it.
The paper-test subset excludes every page appearing in the development set.
This is not ASQA evaluation and never sets human_adjudicated=True.
"""
from collections import Counter
from pathlib import Path
import random

from .public_labels import jsonl, fever_source_ids
from .models import HuggingFace, nli_tokenizer
from .storage import ROOT, read_json, write_json, file_digest


def page_lines(raw):
    result = {}
    for line in raw.splitlines():
        parts = line.split('\t')
        if len(parts) >= 2 and parts[0].isdigit():
            result[int(parts[0])] = parts[1]
    return result


def gold_pairs(rows, pages, excluded_pages=frozenset()):
    for row in rows:
        if row['label'] not in ('SUPPORTS', 'REFUTES'):
            continue
        # A multi-sentence FEVER proof requires a separate joint-evidence
        # protocol. Never claim that one sentence supports the entire claim.
        singles = [group[0] for group in row['evidence'] if len(group) == 1
                   and group[0][2] is not None and group[0][3] is not None]
        for _, _, page, line_id in singles:
            if page in excluded_pages or page not in pages or line_id not in pages[page]:
                continue
            premise = page.replace('_', ' ') + '. ' + pages[page][line_id]
            yield {'claim_id': row['id'], 'page_id': page, 'line_id': line_id,
                   'label': row['label'], 'premise': premise, 'hypothesis': row['claim']}
            break


def run(split: str, output: Path, root: Path = ROOT):
    if split not in ('paper_dev', 'paper_test'):
        raise ValueError('Only the published labeled paper dev/test splits are supported')
    base = root / 'data/public/fever'
    pages = {row['id']: page_lines(row['lines']) for row in jsonl(base / 'gold_pages.jsonl')}
    dev = list(jsonl(base / 'paper_dev.jsonl'))
    excluded = set().union(*(fever_source_ids(row) for row in dev)) if split == 'paper_test' else set()
    rows = list(jsonl(base / f'{split}.jsonl'))
    available = list(gold_pairs(rows, pages))
    candidates = [row for row in available if row['page_id'] not in excluded]
    config = read_json(root / 'configs/default.json')
    tokenizer = nli_tokenizer(config['nli_model'])
    pairs = [row for row in candidates if len(tokenizer(row['premise'], row['hypothesis'],
                                              truncation=False)['input_ids']) <= 512]
    if not pairs:
        raise ValueError('No FEVER gold sentence pairs available')
    hf = HuggingFace(config)
    probabilities = hf.classify([(row['premise'], row['hypothesis']) for row in pairs])
    threshold = config['entailment_threshold']
    counter = Counter()
    for row, probability in zip(pairs, probabilities, strict=True):
        prediction = 'SUPPORTS' if probability['entailment'] >= threshold else (
            'REFUTES' if probability['contradiction'] >= config['contradiction_detection_threshold']
            else 'UNCERTAIN')
        row['probabilities'] = probability
        row['prediction'] = prediction
        counter[(row['label'], prediction)] += 1
    result = {'protocol': 'fever-single-gold-sentence-nli-v1', 'split': split,
              'published_label_origin': 'FEVER 2018 paper split; no project human adjudication',
              'human_adjudicated': False, 'model': config['nli_model'],
              'dataset_sha256': file_digest(base / f'{split}.jsonl'),
              'evidence_sha256': file_digest(base / 'gold_pages.jsonl'),
              'development_page_exclusion_count': len(excluded),
              'thresholds': {'entailment': threshold,
                             'contradiction': config['contradiction_detection_threshold']},
              'coverage': {'eligible_single_sentence_pairs': len(pairs),
                           'available_before_page_disjoint_filter': len(available),
                           'excluded_development_page_overlap': len(available) - len(candidates),
                           'excluded_oversized_pairs': len(candidates) - len(pairs),
                           'all_labeled_claims': len(rows)},
              'confusion': {f'{gold}/{predicted}': count for (gold, predicted), count in counter.items()},
              'records': pairs}
    write_json(output, result)
    return output


def calibrate_development(validation_file: Path, output: Path):
    """Fit a support probability map on published FEVER development labels only."""
    from sklearn.isotonic import IsotonicRegression
    data = read_json(validation_file)
    if data.get('protocol') != 'fever-single-gold-sentence-nli-v1' or data.get('split') != 'paper_dev':
        raise ValueError('Only the FEVER paper development validation is calibratable')
    rows = data['records']
    x = [row['probabilities']['entailment'] for row in rows]
    y = [int(row['label'] == 'SUPPORTS') for row in rows]
    if len(rows) < 20 or set(y) != {0, 1}:
        raise ValueError('Need both FEVER support and refutation labels')
    model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(x, y)
    write_json(output, {'protocol': 'fever-public-support-isotonic-v1',
                        'source_split': 'paper_dev', 'source_sha256': file_digest(validation_file),
                        'published_label_origin': data['published_label_origin'],
                        'human_adjudicated': False,
                        'applicability': 'single-sentence FEVER support versus refutation only; '
                                         'not a safe-removal or ASQA calibration',
                        'model': data['model'], 'x': model.X_thresholds_.tolist(),
                        'y': model.y_thresholds_.tolist(), 'n': len(rows)})
    return output


def export_controlled_sources(output: Path, limit: int = 100, seed: int = 42,
                              root: Path = ROOT):
    """Make deterministic FEVER-supported source fixtures; no corruptions run."""
    if limit < 1:
        raise ValueError('Positive limit required')
    base = root / 'data/public/fever'
    pages = {row['id']: page_lines(row['lines']) for row in jsonl(base / 'gold_pages.jsonl')}
    rows = list(jsonl(base / 'paper_dev.jsonl'))
    supported = list(gold_pairs((row for row in rows if row['label'] == 'SUPPORTS'), pages))
    distractors = list(gold_pairs((row for row in rows if row['label'] == 'REFUTES'), pages))
    rng = random.Random(seed)
    output_rows = []
    for row in supported[:limit]:
        pool = [candidate for candidate in distractors if candidate['page_id'] != row['page_id']]
        sampled = rng.sample(pool, min(12, len(pool)))
        docs = [{'id': 1, 'source_id': row['page_id'], 'title': row['page_id'].replace('_', ' '),
                 'text': row['premise']}]
        docs.extend({'id': index + 2, 'source_id': item['page_id'],
                     'title': item['page_id'].replace('_', ' '), 'text': item['premise']}
                    for index, item in enumerate(sampled))
        output_rows.append({'id': row['claim_id'], 'claim': row['hypothesis'],
                            'docs': docs, 'gold_citations': [1], 'verified_supported': True,
                            'published_label_origin': 'FEVER paper_dev SUPPORTS; single gold sentence',
                            'gold_page_id': row['page_id'], 'gold_line_id': row['line_id']})
    write_json(output, output_rows)
    return output
