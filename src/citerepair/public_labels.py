"""Provenance and split guards for published FEVER and RAGTruth labels.

Preparation is read-only with respect to labels and performs no model inference.
FEVER NOT ENOUGH INFO has no gold evidence, so it cannot be treated as a
negative premise/claim pair without a separately specified retrieval protocol.
"""
import json
import zipfile
from pathlib import Path

from .storage import ROOT, file_digest, write_json

FEVER_URL = 'https://fever.ai/dataset/fever.html'
RAGTRUTH_URL = 'https://github.com/ParticleMedia/RAGTruth'
FEVER_LABELS = {'SUPPORTS', 'REFUTES', 'NOT ENOUGH INFO'}


def jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def fever_source_ids(row):
    return {str(item[2]) for group in row['evidence'] for item in group if item[2] is not None}


def fever_index(path: Path):
    ids, sources, labels = set(), set(), {}
    for row in jsonl(path):
        if row['id'] in ids or row['label'] not in FEVER_LABELS or not row['claim'].strip():
            raise ValueError(f'Invalid or duplicate FEVER annotation in {path}')
        ids.add(row['id'])
        sources.update(fever_source_ids(row))
        labels[row['label']] = labels.get(row['label'], 0) + 1
    return {'claim_ids': ids, 'source_ids': sources, 'labels': labels}


def ragtruth_index(path: Path):
    ids = set()
    splits = {'train': set(), 'test': set()}
    counts = {'implicit_true_spans': 0, 'ambiguous_spans': 0, 'bad_quality': 0}
    for row in jsonl(path):
        if row['id'] in ids or row['split'] not in splits:
            raise ValueError('Invalid or duplicate RAGTruth annotation')
        ids.add(row['id'])
        splits[row['split']].add(str(row['source_id']))
        counts['bad_quality'] += row.get('quality') != 'good'
        for label in row['labels']:
            start, end = label['start'], label['end']
            if not 0 <= start < end <= len(row['response']) or row['response'][start:end] != label['text']:
                raise ValueError(f'RAGTruth label crosses answer boundary: {row["id"]}')
            counts['implicit_true_spans'] += bool(label.get('implicit_true'))
            counts['ambiguous_spans'] += 'ambiguous' in str(label.get('label_type', '')).lower()
    return {'response_ids': ids, 'source_ids': splits, 'counts': counts}


def audit(root: Path = ROOT):
    base = root / 'data' / 'public' / 'fever'
    paths = {split: base / f'{split}.jsonl' for split in ('train', 'paper_dev', 'paper_test')}
    if any(not path.exists() for path in paths.values()):
        raise FileNotFoundError('Download the three official FEVER label files first')
    fever = {name: fever_index(path) for name, path in paths.items()}
    rag_path = root / 'data' / 'ragtruth' / 'response.jsonl'
    rag = ragtruth_index(rag_path)
    overlaps = {}
    for a, b in (('train', 'paper_dev'), ('train', 'paper_test'), ('paper_dev', 'paper_test')):
        overlaps[f'{a}/{b}'] = {'claim_ids': len(fever[a]['claim_ids'] & fever[b]['claim_ids']),
                               'wiki_page_ids': len(fever[a]['source_ids'] & fever[b]['source_ids'])}
    result = {
        'protocol': 'public-label-provenance-v1',
        'fever': {'source': FEVER_URL, 'license': 'Wikipedia article terms or CC BY-SA 3.0; see official FEVER license',
                  'files': {name: {'sha256': file_digest(paths[name]),
                                   'claims': len(index['claim_ids']), 'labels': index['labels'],
                                   'wiki_page_ids': len(index['source_ids'])}
                            for name, index in fever.items()}, 'overlaps': overlaps,
                  'evidence_text_available': (base / 'wiki-pages.zip').exists()},
        'ragtruth': {'source': RAGTRUTH_URL, 'license': 'MIT repository license',
                     'response_sha256': file_digest(rag_path),
                     'responses': len(rag['response_ids']), 'counts': rag['counts'],
                     'train_test_source_overlap': len(rag['source_ids']['train'] & rag['source_ids']['test'])},
        'calibration_executed': False,
        'human_adjudicated': False,
    }
    return result


def extract_fever_evidence(root: Path = ROOT):
    """Materialize only labeled gold pages from the pinned 2017 wiki archive.

    Dataset preparation only. This does not run calibration or make predictions.
    """
    base = root / 'data' / 'public' / 'fever'
    archive = base / 'wiki-pages.zip'
    if not archive.exists():
        raise FileNotFoundError('Official FEVER wiki-pages.zip is required')
    target_ids = set()
    for split in ('paper_dev', 'paper_test'):
        for row in jsonl(base / f'{split}.jsonl'):
            target_ids.update(fever_source_ids(row))
    output = base / 'gold_pages.jsonl'
    found = set()
    with zipfile.ZipFile(archive) as compressed, output.open('w', encoding='utf-8') as destination:
        for name in compressed.namelist():
            if not name.startswith('wiki-pages/') or not name.endswith('.jsonl'):
                continue
            with compressed.open(name) as handle:
                for raw in handle:
                    row = json.loads(raw)
                    if row.get('id') in target_ids:
                        destination.write(json.dumps({'id': row['id'], 'lines': row['lines']}, ensure_ascii=False) + '\n')
                        found.add(row['id'])
    result = {'pages': len(found), 'requested_pages': len(target_ids),
              'missing_page_ids': sorted(target_ids - found),
              'sha256': file_digest(output), 'wiki_archive_sha256': file_digest(archive)}
    write_json(base / 'gold_pages_manifest.json', result)
    return result


def main():
    result = audit()
    output = ROOT / 'data' / 'public' / 'provenance.json'
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
