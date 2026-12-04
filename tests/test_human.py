import csv
from zipfile import ZipFile

from citerepair.human import export, agreement, risk_coverage
from citerepair.storage import write_json, read_json


def test_blinded_export_and_agreement(tmp_path):
    run = tmp_path / 'results' / 'manual-fixture'
    write_json(run / 'manifest.json', {'run_mode': 'benchmark'})
    write_json(run / 'checkpoint.json', {'status': 'complete', 'completed': {'q1': 'hash'}})
    write_json(run / 'questions' / 'one.json', {
        'id': 'q1', 'docs': [{'id': 1, 'text': 'Paris is in France.'}],
        'initial': {'answer': 'Paris is in France [1].', 'claims': [{'id': 0, 'text': 'Paris is in France.'}]},
        'outputs': {'SCCR': {'answer': 'Paris is in France [1].', 'decisions': [{'citations': [1], 'changed': True, 'confidence': .9}]},
                    'NCR': {'answer': 'Paris is in France [1].', 'decisions': [{'citations': [1], 'changed': True, 'confidence': .5}]}}})
    folder = export('manual-fixture', reviewers=2, root=tmp_path)
    assert (run / 'human-annotation-private-key.json').exists()
    assert not (folder / 'private-method-key.json').exists()
    with ZipFile(folder / 'reviewer-1.xlsx') as archive:
        assert archive.testzip() is None
        assert b'PENDING' in archive.read('xl/worksheets/sheet1.xml')
        assert b'SCCR' not in archive.read('xl/worksheets/sheet1.xml')
    rows = list(csv.DictReader((folder / 'reviewer-1.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 2 and all(row['support_label'] == 'PENDING' for row in rows)
    for reviewer, labels in [(1, ['supported', 'unsupported']), (2, ['supported', 'supported'])]:
        for row, label in zip(rows, labels):
            row['support_label'] = label
        with (folder / f'reviewer-{reviewer}.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    report = agreement(folder / 'reviewer-1.csv', folder / 'reviewer-2.csv', folder / 'agreement.json')
    values = read_json(report)['metrics']['support_label']
    assert values['n'] == 2 and values['observed_agreement'] == .5
    assert (folder / 'agreement-adjudication.csv').exists()
    for row in rows:
        row['citation_correctness_label'] = 'correct'
    with (folder / 'reviewer-1.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    path = risk_coverage(folder / 'reviewer-1.csv', run / 'human-annotation-private-key.json', folder / 'risk.json')
    assert read_json(path)['curves']['SCCR']['labeled_attempts'] == 1
