"""Read-only FEVER calibration diagnostic on the published, disjoint test split."""
from bisect import bisect_right
from pathlib import Path

from .storage import ROOT, read_json, write_json, file_digest


def _map(probability, knots_x, knots_y):
    index = bisect_right(knots_x, probability)
    if index == 0:
        return knots_y[0]
    if index >= len(knots_x):
        return knots_y[-1]
    left, right = index - 1, index
    if knots_x[left] == knots_x[right]:
        return knots_y[right]
    weight = (probability - knots_x[left]) / (knots_x[right] - knots_x[left])
    return knots_y[left] * (1 - weight) + knots_y[right] * weight


def run(output: Path, root: Path = ROOT):
    dev_path = root / 'results/public-fever-dev.json'
    test_path = root / 'results/public-fever-test.json'
    map_path = root / 'configs/fever-public-support.json'
    dev, test, support_map = map(read_json, (dev_path, test_path, map_path))
    if (dev['split'] != 'paper_dev' or test['split'] != 'paper_test' or
            support_map['source_sha256'] != file_digest(dev_path) or
            support_map['model'] != test['model']):
        raise ValueError('FEVER calibration provenance or model mismatch')
    if {row['page_id'] for row in dev['records']} & {row['page_id'] for row in test['records']}:
        raise ValueError('FEVER development/test evidence page overlap')
    labels = [int(row['label'] == 'SUPPORTS') for row in test['records']]
    raw = [row['probabilities']['entailment'] for row in test['records']]
    mapped = [_map(p, support_map['x'], support_map['y']) for p in raw]
    def brier(values):
        return sum((p - y) ** 2 for p, y in zip(values, labels, strict=True)) / len(labels)
    def ece(values):
        total = 0.0
        for index in range(10):
            positions = [j for j, p in enumerate(values)
                         if index / 10 <= p < (index + 1) / 10 or index == 9 and p == 1]
            if positions:
                confidence = sum(values[j] for j in positions) / len(positions)
                accuracy = sum(labels[j] for j in positions) / len(positions)
                total += len(positions) / len(labels) * abs(confidence - accuracy)
        return total
    report = {'protocol': 'fever-public-support-calibration-audit-v1',
              'development_size': len(dev['records']), 'disjoint_test_size': len(test['records']),
              'model': test['model'], 'knots': len(support_map['x']),
              'raw_brier': brier(raw), 'calibrated_brier': brier(mapped),
              'raw_ece_10': ece(raw), 'calibrated_ece_10': ece(mapped),
              'application': 'FEVER single-gold-sentence support/refutation probability only; no ASQA edit or removal threshold',
              'dev_sha256': file_digest(dev_path), 'test_sha256': file_digest(test_path),
              'map_sha256': file_digest(map_path)}
    write_json(output, report)
    return report
