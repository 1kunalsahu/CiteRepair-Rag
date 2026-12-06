"""Independent MiniLM validation on existing authentic FEVER gold-sentence pairs."""
from collections import Counter
from pathlib import Path

from .models import HuggingFace
from .storage import ROOT, read_json, write_json, file_digest


def run(output: Path, cfg: dict, root: Path = ROOT):
    if cfg['evaluator_model'] == cfg['nli_model']:
        raise ValueError('Evaluator must differ from repair verifier')
    datasets = {name: read_json(root / f'results/public-fever-{name}.json')
                for name in ('dev', 'test')}
    if {row['page_id'] for row in datasets['dev']['records']} & {
            row['page_id'] for row in datasets['test']['records']}:
        raise ValueError('FEVER pages overlap across development and test')
    hf = HuggingFace(cfg)
    reports = {}
    for name, dataset in datasets.items():
        rows = dataset['records']
        probs = hf.classify([(row['premise'], row['hypothesis']) for row in rows],
                            cfg['evaluator_model'])
        confusion = Counter()
        for row, probability in zip(rows, probs, strict=True):
            predicted = ('SUPPORTS' if probability['entailment'] >= cfg['entailment_threshold']
                         and probability['contradiction'] <= cfg['contradiction_threshold'] else
                         'REFUTES' if probability['contradiction'] >= cfg['contradiction_detection_threshold']
                         else 'UNCERTAIN')
            confusion[f"{row['label']}/{predicted}"] += 1
        reports[name] = {'split': dataset['split'], 'size': len(rows),
                         'accuracy': sum(row['label'] == (
                             'SUPPORTS' if p['entailment'] >= cfg['entailment_threshold']
                             and p['contradiction'] <= cfg['contradiction_threshold'] else
                             'REFUTES' if p['contradiction'] >= cfg['contradiction_detection_threshold']
                             else 'UNCERTAIN') for row, p in zip(rows, probs, strict=True)) / len(rows),
                         'confusion': dict(confusion),
                         'dataset_sha256': file_digest(root / f'results/public-fever-{name}.json')}
    report = {'protocol': 'independent-fever-gold-sentence-nli-v1',
              'model': cfg['evaluator_model'], 'repair_model': cfg['nli_model'],
              'thresholds': {key: cfg[key] for key in ('entailment_threshold',
                            'contradiction_threshold', 'contradiction_detection_threshold')},
              'authentic_label_origin': 'FEVER paper_dev and page-disjoint paper_test',
              'not_safe_removal_calibration': True, 'splits': reports}
    write_json(output, report)
    return report
