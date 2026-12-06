"""Read-only decision audit of stored runs; no research execution."""
from collections import Counter
from pathlib import Path
import json
import sys


def main(folder: Path):
    reasons = Counter()
    disagreements = Counter()
    for path in sorted((folder / 'questions').glob('*.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        outputs = row['outputs']
        if not {'CECR', 'MEGCR', 'SCCR'} <= outputs.keys():
            continue
        for c, m, s in zip(outputs['CECR']['decisions'], outputs['MEGCR']['decisions'],
                           outputs['SCCR']['decisions'], strict=True):
            reasons[s['reason']] += 1
            if c['citations'] != s['citations']:
                disagreements['CECR_vs_SCCR'] += 1
                disagreements['CECR=' + c['reason'] + '/SCCR=' + s['reason']] += 1
            if m['citations'] != s['citations']:
                disagreements['MEGCR_vs_SCCR'] += 1
                disagreements['MEGCR=' + m['reason'] + '/SCCR=' + s['reason']] += 1
    print(json.dumps({'sccr_reasons': reasons, 'citation_disagreements': disagreements}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
