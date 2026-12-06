"""Export controlled development results; no inference and no natural ASQA merge."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    directory = args.run
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    checkpoint = json.loads((directory / 'checkpoint.json').read_text(encoding='utf-8'))
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if checkpoint['status'] != 'complete' or checkpoint['completed'] != checkpoint['requested']:
        raise ValueError('Only a complete controlled run may produce final controlled reports')
    questions = [json.loads(path.read_text(encoding='utf-8')) for path in
                 sorted((directory / 'questions').glob('*.json'))]
    if len(questions) != checkpoint['requested'] or summary['examples'] != len(questions):
        raise ValueError('Controlled coverage mismatch')
    fields = ['method', 'faithfulness', 'ucr', 'citation_f1']
    primary = [{key: row[key] for key in fields} for row in summary['primary']]
    with (directory / 'primary_metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(primary)
    (directory / 'primary_metrics.json').write_text(json.dumps({
        'protocol': summary['protocol'], 'scope': 'controlled FEVER development, pooled automatic NLI proxy',
        'not_natural_asqa': True, 'not_official_alce': True,
        'source_code_sha256': manifest['source_code_sha256'], 'metrics': primary}, indent=2), encoding='utf-8')
    diagnostics = {}
    factual_types = {'entity_replacement', 'date_corruption', 'numerical_corruption',
                     'negation_corruption', 'relation_corruption'}
    for method in manifest['methods']:
        decisions = Counter()
        edits = []
        for row in questions:
            output = row['outputs'][method]
            decision = output['decision']
            state = decision.get('eacr', {})
            before = row['before_claim']
            after = decision.get('replacement_claim', before)
            removed = bool(decision.get('remove_claim'))
            changed_citations = decision['citations'] != row['before_citations']
            if changed_citations:
                decisions['citation_changes'] += 1
            if state:
                decisions['edit_abstentions'] += state['edit_outcome'] == 'abstained'
                decisions['accepted_edits'] += state['edit_outcome'] != 'abstained'
                decisions['invalid_local_quotes'] += state.get('single_source_edit', {}).get('reason') == 'invalid_or_unverifiable_proposal'
            decisions['corrections'] += before != after
            decisions['removals'] += removed
            is_originally_correct = row['type'] not in factual_types
            decisions['correct_claims_preserved'] += is_originally_correct and before == after and not removed
            decisions['correct_claims_total'] += is_originally_correct
            decisions['false_edits_on_correct_claims'] += is_originally_correct and (before != after or removed)
            decisions['exact_machine_corruption_restorations'] += (
                row['type'] in factual_types and after == row['original_supported_claim'] and before != after)
            if before != after or removed:
                edits.append({'index': row['index'], 'source_id': row['source_id'],
                              'type': row['type'], 'before': before, 'after': None if removed else after,
                              'published_supported_original': row['original_supported_claim'],
                              'exact_original_restored': after == row['original_supported_claim'],
                              'citations': decision['citations'],
                              'evidence': state.get('single_source_edit', {}).get('source_span'),
                              'repair_verification': state.get('single_source_edit', {}).get('repair_verification'),
                              'independent_final_label': output['per_claim'][0]['label']})
        diagnostics[method] = {'counts': dict(decisions), 'edits': edits,
                               'edit_gate_reasons': next(x['edit_gate_reasons'] for x in summary['primary']
                                                         if x['method'] == method)}
    (directory / 'diagnostics.json').write_text(json.dumps({
        'scope': 'Controlled FEVER development; authentic SUPPORTS originals, machine-generated corruptions',
        'limitations': 'Exact original restoration is not independent human validation of natural ASQA editing.',
        'methods': diagnostics}, ensure_ascii=False, indent=2), encoding='utf-8')
    print({'examples': len(questions), 'methods': len(primary),
           'experimental_edits': diagnostics['EACR_SINGLE_SOURCE_EXPERIMENTAL']['counts']['corrections']})


if __name__ == '__main__':
    main()
