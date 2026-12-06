"""Three prespecified primary metrics; detailed diagnostics stay separate."""
import csv
from pathlib import Path
from .evaluation import ratio
from .storage import write_json

PRIMARY = ('faithfulness', 'unsupported_claim_rate', 'citation_f1')
LABELS = {'faithfulness': 'Faithfulness', 'unsupported_claim_rate': 'Unsupported-Claim Rate',
          'citation_f1': 'Citation F1'}


def aggregate(records):
    groups = {}
    for record in records:
        method = record['method']
        counts = record['metrics']['counts']
        required = ('evaluable_claims', 'supported_kept', 'unsupported_kept',
                    'contradicted_kept', 'correct_citations', 'citations', 'supported_cited')
        if any(key not in counts for key in required):
            raise ValueError('Historical metrics are incompatible with primary v2 reporting; reevaluate separately')
        total = groups.setdefault(method, {key: 0 for key in required})
        for key in required:
            total[key] += counts[key]
    rows = []
    for method, c in groups.items():
        faithfulness = ratio(c['supported_kept'], c['evaluable_claims'])
        ucr = ratio(c['unsupported_kept'] + c['contradicted_kept'], c['evaluable_claims'])
        precision = ratio(c['correct_citations'], c['citations'])
        recall = ratio(c['supported_cited'], c['supported_kept'])
        f1 = None if precision is None or recall is None else (2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        if faithfulness is not None and abs(faithfulness + ucr - 1) > 1e-12:
            raise AssertionError('Primary claim labels do not partition evaluable claims')
        rows.append({'method': method, 'faithfulness': faithfulness,
                     'unsupported_claim_rate': ucr, 'citation_f1': f1})
    return rows, groups


def write_primary(directory: Path, records, provenance):
    directory.mkdir(parents=True, exist_ok=True)
    rows, denominators = aggregate(records)
    labels = {'UNCHANGED': 'Original RAG (UNCHANGED)',
              'SCCR_LITE': 'SCCR-Lite', 'SCCR_FULL': 'SCCR-Full',
              'SCCR_CRITIC': 'SCCR + Critic Removal',
              'SCCR_CRITIC_EXPERIMENTAL': 'SCCR + Experimental Critic',
              'EACR_CITATION': 'EACR Citation (experimental)',
              'EACR_CRITIC_REMOVE': 'EACR Critic Remove (experimental)',
              'EACR_CRITIC_REPAIR': 'EACR Critic Repair (experimental)',
              'EACR_FULL': 'EACR Full (experimental)'}
    if (provenance.get('operating_mode') == 'citation+critic' and
            provenance.get('critic_action') == 'remove' and
            'SCCR_CRITIC' not in provenance.get('methods', ())):
        labels['SCCR'] = 'SCCR + Critic Removal'
    method_ids = {}
    for row in rows:
        raw = row['method']
        row['method'] = labels.get(raw, raw)
        method_ids[row['method']] = raw
    with (directory / 'primary_metrics.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=('method', *PRIMARY))
        writer.writeheader()
        writer.writerows(rows)
    write_json(directory / 'primary_metrics.json', {
        'scope': provenance.get('scope', 'independent claim-level automatic proxy; not official ALCE or human evaluation'),
        'aggregation': 'pooled integer claim/citation counts across completed questions; not question-level macro averages',
        'metrics': rows, 'method_ids': method_ids,
        'denominators': denominators, 'provenance': provenance})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stems = {'faithfulness': 'faithfulness_comparison',
             'unsupported_claim_rate': 'ucr_comparison', 'citation_f1': 'citation_f1_comparison'}
    for key, stem in stems.items():
        fig, ax = plt.subplots(figsize=(max(7, len(rows) * 1.05), 4.5))
        values = [row[key] for row in rows]
        bars = ax.bar([row['method'] for row in rows], [100 * (value or 0) for value in values], color='#29658A')
        for bar, value in zip(bars, values, strict=True):
            if value is None:
                ax.text(bar.get_x() + bar.get_width() / 2, 2, 'N/A', ha='center')
        ax.set(ylabel='Percent', ylim=(0, 105), title='Pooled ' + LABELS[key] + ' — ' + provenance.get('status', 'independent NLI proxy'))
        ax.tick_params(axis='x', labelrotation=35)
        fig.tight_layout()
        for extension in ('png', 'svg', 'pdf'):
            fig.savefig(directory / f'{stem}.{extension}', dpi=240)
        plt.close(fig)
    import numpy as np
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.2), 5))
    x = np.arange(len(rows))
    for index, key in enumerate(PRIMARY):
        values = [row[key] for row in rows]
        ax.bar(x + (index - 1) * .25, [100 * (value or 0) for value in values],
               width=.24, label=LABELS[key])
    ax.set(xticks=x, xticklabels=[row['method'] for row in rows],
           ylabel='Percent', ylim=(0, 105), title='Pooled primary metrics — ' + provenance.get('status', 'independent NLI proxy'))
    ax.tick_params(axis='x', labelrotation=35)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.32), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .18, 1, 1))
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(directory / f'combined_metrics_comparison.{extension}', dpi=240)
    plt.close(fig)
    return rows
