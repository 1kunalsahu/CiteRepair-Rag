"""Blinded annotation exports and paired reviewer agreement; no invented labels."""
from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

from .storage import ROOT, read_json, write_json

FIELDS = ['anonymous_example_id', 'claim', 'evidence', 'cited_source',
          'original_response', 'repaired_response', 'support_label',
          'citation_correctness_label', 'citation_completeness_label',
          'preservation_label', 'reviewer_confidence', 'comments']
LABELS = FIELDS[6:10]
ALLOWED = {
    'support_label': {'supported', 'unsupported', 'contradicted', 'uncertain'},
    'citation_correctness_label': {'correct', 'incorrect', 'uncertain'},
    'citation_completeness_label': {'complete', 'incomplete', 'uncertain'},
    'preservation_label': {'preserved', 'changed', 'uncertain'},
}


def _column(number):
    result = ''
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def write_xlsx(path: Path, rows: list[dict]):
    """Write a minimal standards-compliant XLSX with inline strings."""
    all_rows = [FIELDS] + [[str(row.get(field, '')) for field in FIELDS] for row in rows]
    cells = []
    for row_index, values in enumerate(all_rows, 1):
        cells.append('<row r="%d">%s</row>' % (row_index, ''.join(
            '<c r="%s%d" t="inlineStr"><is><t>%s</t></is></c>' %
            (_column(col), row_index, escape(value)) for col, value in enumerate(values, 1))))
    worksheet = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                 '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
                 '<sheetData>' + ''.join(cells) + '</sheetData></worksheet>')
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', '<?xml version="1.0" encoding="UTF-8"?>'
                         '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                         '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                         '<Default Extension="xml" ContentType="application/xml"/>'
                         '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                         '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                         '</Types>')
        archive.writestr('_rels/.rels', '<?xml version="1.0" encoding="UTF-8"?>'
                         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                         '</Relationships>')
        archive.writestr('xl/workbook.xml', '<?xml version="1.0" encoding="UTF-8"?>'
                         '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                         'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                         '<sheets><sheet name="Annotations" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels', '<?xml version="1.0" encoding="UTF-8"?>'
                         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                         '</Relationships>')
        archive.writestr('xl/worksheets/sheet1.xml', worksheet)


def export(run_id: str, reviewers: int = 2, seed: int = 42, root: Path = ROOT):
    if reviewers < 2:
        raise ValueError('At least two independent reviewers are required')
    directory = root / 'results' / run_id
    manifest = read_json(directory / 'manifest.json')
    checkpoint = read_json(directory / 'checkpoint.json')
    if checkpoint['status'] != 'complete' or manifest['run_mode'] != 'benchmark':
        raise ValueError('Human research export requires a completed manual benchmark')
    questions = [read_json(p) for p in sorted((directory / 'questions').glob('*.json'))]
    if len(questions) != len(checkpoint['completed']):
        raise ValueError('Checkpoint and result count differ')
    rows, key = [], {}
    for question in questions:
        evidence_pool = '\n\n'.join(f"[{doc['id']}] {doc.get('title', '')}\n{doc['text']}" for doc in question['docs'])
        for method, result in question['outputs'].items():
            for claim, decision in zip(question['initial']['claims'], result['decisions'], strict=True):
                identity = f"{run_id}|{question['id']}|{method}|{claim['id']}"
                anonymous = hashlib.sha256(identity.encode()).hexdigest()[:16]
                key[anonymous] = {'question_id': question['id'], 'method': method, 'claim_id': claim['id'],
                                  'changed': decision['changed'], 'confidence': decision.get('confidence', 0)}
                citations = [str(i) for i in decision['citations']]
                rows.append({'anonymous_example_id': anonymous, 'claim': claim['text'],
                             'evidence': evidence_pool,
                             'cited_source': ', '.join(citations),
                             'original_response': question['initial']['answer'],
                             'repaired_response': result['answer'],
                             **{label: 'PENDING' for label in LABELS},
                             'reviewer_confidence': 'PENDING', 'comments': ''})
    random.Random(seed).shuffle(rows)
    out = directory / 'human-annotation'
    out.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'human-annotation-private-key.json', key)
    for reviewer in range(1, reviewers + 1):
        name = f'reviewer-{reviewer}'
        with (out / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        write_xlsx(out / f'{name}.xlsx', rows)
    return out


def _annotations(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not set(FIELDS) <= row.keys() for row in rows):
        raise ValueError('Annotation file is empty or missing required columns')
    indexed = {row['anonymous_example_id']: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate anonymous example ID')
    for row in rows:
        for field in LABELS:
            value = row[field].strip().lower()
            if value not in ALLOWED[field] | {'pending', ''}:
                raise ValueError(f'Invalid {field}: {value}')
    return indexed


def agreement(reviewer_a: Path, reviewer_b: Path, output: Path):
    a, b = _annotations(reviewer_a), _annotations(reviewer_b)
    if set(a) != set(b):
        raise ValueError('Reviewers must annotate identical anonymous IDs')
    report, disagreements = {}, []
    for field in LABELS:
        pairs = [(a[i][field].strip().lower(), b[i][field].strip().lower(), i) for i in sorted(a)]
        pairs = [(x, y, i) for x, y, i in pairs if x not in ('pending', '') and y not in ('pending', '')]
        if not pairs:
            report[field] = {'n': 0, 'observed_agreement': None, 'cohen_kappa': None}
            continue
        categories = sorted(ALLOWED[field])
        n = len(pairs)
        observed = sum(x == y for x, y, _ in pairs) / n
        expected = sum(sum(x == category for x, _, _ in pairs) *
                       sum(y == category for _, y, _ in pairs) for category in categories) / (n * n)
        kappa = (observed - expected) / (1 - expected) if expected < 1 else None
        report[field] = {'n': n, 'observed_agreement': observed, 'cohen_kappa': kappa,
                         'confusion': {x + '|' + y: sum(p == x and q == y for p, q, _ in pairs)
                                       for x in categories for y in categories}}
        disagreements.extend({'anonymous_example_id': i, 'field': field, 'reviewer_1': x,
                              'reviewer_2': y, 'adjudicated_label': 'PENDING', 'comments': ''}
                             for x, y, i in pairs if x != y)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {'reviewers': [str(reviewer_a), str(reviewer_b)], 'metrics': report,
                        'eligible_examples': len(a), 'adjudication_status': 'pending'})
    with output.with_name(output.stem + '-adjudication.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['anonymous_example_id', 'field', 'reviewer_1', 'reviewer_2', 'adjudicated_label', 'comments'])
        writer.writeheader()
        writer.writerows(disagreements)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for field, value in report.items():
        if not value['n']:
            continue
        categories = sorted(ALLOWED[field])
        matrix = [[value['confusion'][left + '|' + right] for right in categories] for left in categories]
        figure, axis = plt.subplots(figsize=(5, 4))
        axis.imshow(matrix, cmap='Blues')
        axis.set(xticks=range(len(categories)), yticks=range(len(categories)),
                 xticklabels=categories, yticklabels=categories,
                 xlabel='Reviewer 2', ylabel='Reviewer 1', title=field.replace('_', ' '))
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                axis.text(j, i, str(count), ha='center', va='center')
        figure.tight_layout()
        for extension in ('png', 'svg', 'pdf'):
            figure.savefig(output.with_name(output.stem + '-' + field + '-confusion.' + extension), dpi=180)
        plt.close(figure)
    return output


def risk_coverage(adjudicated: Path, private_key: Path, output: Path):
    """Empirical false-attribution risk among labeled attempted repairs only."""
    labels = _annotations(adjudicated)
    key = read_json(private_key)
    if set(labels) != set(key):
        raise ValueError('Adjudicated IDs and private method key differ')
    methods = sorted({item['method'] for item in key.values()})
    curves = {}
    calibration = {}
    for method in methods:
        eligible = [(float(meta['confidence']), labels[identifier]['citation_correctness_label'].strip().lower())
                    for identifier, meta in key.items() if meta['method'] == method and meta['changed']
                    and isinstance(meta.get('confidence'), (int, float))
                    and labels[identifier]['citation_correctness_label'].strip().lower() in ('correct', 'incorrect')]
        eligible.sort(reverse=True)
        points = []
        for count in range(1, len(eligible) + 1):
            accepted = eligible[:count]
            points.append({'coverage': count / len(eligible),
                           'false_attribution_risk': sum(label == 'incorrect' for _, label in accepted) / count,
                           'accepted': count, 'threshold': accepted[-1][0]})
        curves[method] = {'labeled_attempts': len(eligible), 'points': points}
        bins = []
        for index in range(5):
            lower, upper = index / 5, (index + 1) / 5
            group = [(confidence, label) for confidence, label in eligible
                     if lower <= confidence < upper or index == 4 and confidence == upper]
            if group:
                bins.append({'mean_confidence': sum(confidence for confidence, _ in group) / len(group),
                             'observed_correct_rate': sum(label == 'correct' for _, label in group) / len(group),
                             'n': len(group), 'lower': lower, 'upper': upper})
        calibration[method] = bins
    write_json(output, {'source': str(adjudicated), 'metric_scope': 'human-labeled attempted repairs only',
                        'curves': curves, 'calibration': calibration})
    if any(value['points'] for value in curves.values()):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(6, 4))
        for method, value in curves.items():
            if value['points']:
                axis.plot([point['coverage'] for point in value['points']],
                          [point['false_attribution_risk'] for point in value['points']],
                          marker='o', label=method)
        axis.set(xlabel='Accepted repair coverage', ylabel='Human-labeled false attribution risk',
                 xlim=(0, 1), ylim=(0, 1))
        axis.legend()
        figure.tight_layout()
        for extension in ('png', 'svg', 'pdf'):
            figure.savefig(output.with_suffix('.' + extension), dpi=180)
        plt.close(figure)
    if any(value for value in calibration.values()):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(5, 5))
        axis.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Ideal')
        for method, bins in calibration.items():
            if bins:
                axis.plot([item['mean_confidence'] for item in bins],
                          [item['observed_correct_rate'] for item in bins], marker='o', label=method)
        axis.set(xlabel='Mean predicted repair confidence', ylabel='Human-labeled correct rate',
                 xlim=(0, 1), ylim=(0, 1))
        axis.legend()
        figure.tight_layout()
        for extension in ('png', 'svg', 'pdf'):
            figure.savefig(output.with_name(output.stem + '-calibration.' + extension), dpi=180)
        plt.close(figure)
    return output
