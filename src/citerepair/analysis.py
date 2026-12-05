"""Manual evaluation, calibration, controlled corruption and report exports."""
import csv
import json
import random
from pathlib import Path
from .storage import ROOT, read_json, write_json, file_digest


def latency_summary(results):
    import numpy as np
    values = [float(row['elapsed_seconds']) for row in results]
    if not values:
        raise ValueError('No completed question latencies')
    return {'n_questions': len(values), 'mean_seconds': float(np.mean(values)),
            'median_seconds': float(np.median(values)),
            'p90_seconds': float(np.quantile(values, .90)),
            'p95_seconds': float(np.quantile(values, .95)),
            'total_seconds': float(sum(values)),
            'scope': 'stored end-to-end question latency; cache state may vary'}


def calibrate(source, destination):
    from sklearn.isotonic import IsotonicRegression
    data = read_json(source)
    if data.get('split') != 'calibration' or not data.get('annotation_protocol'):
        raise ValueError('Explicit held-out calibration split and annotation protocol required')
    rows = data['examples']
    ids = [r['question_id'] for r in rows]
    forbidden = set(data.get('evaluation_question_ids', []))
    if forbidden.intersection(ids) or len(rows) < 20:
        raise ValueError('Need at least 20 held-out labels and no evaluation overlap')
    labels = [r['repair_correct'] for r in rows]
    if set(labels) != {0, 1}:
        raise ValueError('Calibration requires correct and incorrect repair labels')
    model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit([r['score'] for r in rows], labels)
    write_json(destination, {'x': model.X_thresholds_.tolist(), 'y': model.y_thresholds_.tolist(), 'question_ids': sorted(set(ids)), 'source_sha256': file_digest(source), 'annotation_protocol': data['annotation_protocol']})


def corrupt(source, destination, seed):
    from .claims import CITATION, citation_ids
    rng = random.Random(seed)
    examples = read_json(source)
    result = []
    for row in examples:
        # Ground truth must be supplied, not inferred from a citation's existence.
        if row.get('verified_supported') is not True or not row.get('gold_citations'):
            raise ValueError('Controlled benchmark requires verified supported claims and gold citations')
        ids = [d['id'] for d in row['docs']]
        wrong = [i for i in ids if i not in row['gold_citations']]
        if not wrong:
            raise ValueError('No non-gold citation available')
        replacement = '[' + str(rng.choice(wrong)) + ']'
        answer = CITATION.sub(replacement, row['answer'])
        if not citation_ids(row['answer']):
            raise ValueError('Original must contain citations')
        result.append({**row, 'corrupted_answer': answer, 'corruption': 'citation_swap', 'seed': seed})
        result.append({**row, 'corrupted_answer': CITATION.sub('', row['answer']), 'corruption': 'citation_deletion', 'seed': seed})
        result.append({**row, 'corrupted_answer': row['answer'] + '[' + str(max(ids) + 100) + ']', 'corruption': 'invalid_reference', 'seed': seed})
    write_json(destination, result)


def partial_report(directory, manifest, state):
    """Read-only comparison cohort exported outside final benchmark files."""
    from .storage import digest
    from .primary_reporting import write_primary
    if state['status'] not in ('partial', 'failed', 'interrupted', 'interrupted_or_failed') or not state['completed']:
        raise ValueError('Partial inspection requires an incomplete run with completed questions')
    requested = manifest['question_ids']
    if not (set(state['completed']) | set(state['failed'])).issubset(set(requested)):
        raise ValueError('Checkpoint contains an unexpected question ID')
    results = []
    for question_id in requested:
        if question_id not in state['completed']:
            continue
        path = directory / 'questions' / (digest(question_id)[:20] + '.json')
        if file_digest(path) != state['completed'][question_id]:
            raise ValueError(f'Completed question hash mismatch: {question_id}')
        result = read_json(path)
        if result['id'] != question_id or set(result['outputs']) != set(manifest['methods']):
            raise ValueError(f'Completed question methods/ID mismatch: {question_id}')
        results.append(result)
    coverage = {'requested': len(requested), 'completed': len(results),
                'failed': len(state['failed']),
                'remaining': len(requested) - len(results) - len(state['failed']),
                'failed_ids': list(state['failed'])}
    destination = directory / 'partial-inspection'
    records = [{'method': method, 'metrics': result['outputs'][method]['metrics']}
               for result in results for method in manifest['methods']]
    write_primary(destination, records, {
        'run_id': directory.name, 'run_mode': manifest['run_mode'],
        'status': f"PARTIAL {coverage['completed']}/{coverage['requested']} — NOT A COMPLETE BENCHMARK",
        'coverage': coverage,
        'scope': 'PARTIAL independent NLI proxy on identical completed question set; not final/official ALCE',
        'critic_action': manifest['config']['critic_action'],
        'evaluator_model': manifest['config']['evaluator_model'],
        'evaluator_revision': manifest['hf_models'][manifest['config']['evaluator_model']]['revision'],
        'evaluator_version': 'title-aware-span-nli-v2',
        'thresholds': {key: manifest['config'][key] for key in
                       ('entailment_threshold', 'contradiction_threshold',
                        'contradiction_detection_threshold')}})
    (destination / 'COVERAGE.md').write_text(
        '# PARTIAL INSPECTION — NOT A COMPLETE BENCHMARK\n\n'
        f"Completed {coverage['completed']}/{coverage['requested']}; failed {coverage['failed']}; "
        f"remaining {coverage['remaining']}.\n\nFailed question IDs: {', '.join(map(str, coverage['failed_ids'])) or 'none'}\n\n"
        'Every method is compared on the same verified completed question files. '
        'Do not copy these figures into final research results.\n', encoding='utf-8')
    return destination


def process_run(command, run_id, cfg):
    if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_id):
        raise ValueError('Invalid run ID')
    directory = ROOT / 'results' / run_id
    manifest = read_json(directory / 'manifest.json')
    cfg = manifest['config']
    state = read_json(directory / 'checkpoint.json')
    if command == 'partial-report':
        return partial_report(directory, manifest, state)
    if state['status'] != 'complete':
        raise ValueError('Only completed runs may be summarized')
    results = [read_json(p) for p in sorted((directory / 'questions').glob('*.json'))]
    if len(results) != len(state['completed']):
        raise ValueError('Result count mismatch')
    if command in ('report', 'update-paper') and any(
        'evaluable_claims' not in output['metrics'].get('counts', {})
        for result in results for output in result['outputs'].values()):
        raise ValueError('Historical result schema is incompatible with primary v2 reports; use versioned stored reevaluation')
    if command == 'update-paper' and manifest['run_mode'] != 'benchmark':
        raise ValueError('Paper research-result insertion requires a completed manually initiated benchmark; smoke is not research evidence')
    if command in ('report', 'update-paper'):
        write_json(directory / 'efficiency.json', {'run_mode': manifest['run_mode'],
                   'model': manifest['config']['primary_model'],
                   'context': manifest['config']['context'], 'prompt_batch': manifest['config']['num_batch'],
                   **latency_summary(results)})
    if command == 'evaluate':
        from .gpu import exclusive
        from .models import HuggingFace, Ollama
        from .claims import Claim
        from .evaluation import evaluate
        with exclusive():
            Ollama(cfg).unload_all()
            hf = HuggingFace(cfg)
            records = []
            for result in results:
                claims = [Claim(**c) for c in result['initial']['claims']]
                from .factual import nli_premise
                pairs = [(nli_premise(atom, d)['premise'], atom) for c in claims for atom in c.atoms for d in result['docs']]
                probs = hf.classify(pairs, cfg['evaluator_model'])
                for method, output in result['outputs'].items():
                    records.append({'id': result['id'], 'method': method, 'metrics': evaluate(result['initial']['answer'], output['answer'], claims, output['decisions'], result['docs'], probs, cfg, removed=result['mode'] == 'citation+critic' and manifest['config']['critic_action'] == 'remove')})
            destination = directory / 'independent-evaluation-v2.json'
            if destination.exists():
                raise FileExistsError(destination)
            write_json(destination, {'evaluator_version': 'title-aware-span-nli-v2',
                                     'evaluator_model': cfg['evaluator_model'],
                                     'evaluator_revision': manifest['hf_models'][cfg['evaluator_model']]['revision'],
                                     'thresholds': {key: cfg[key] for key in
                                                    ('entailment_threshold', 'contradiction_threshold',
                                                     'contradiction_detection_threshold')},
                                     'definitions': {'faithfulness': 'supported kept / evaluable kept',
                                                     'unsupported_claim_rate': '(unsupported + contradicted kept) / evaluable kept',
                                                     'citation_f1': 'harmonic mean of minimum-cover precision and supported-claim citation recall'},
                                     'records': records})
        return
    import numpy as np
    rows = []
    for method in manifest['methods']:
        metrics = [r['outputs'][method]['metrics'] for r in results]
        record = {'method': method, 'questions': len(results), 'run_mode': manifest['run_mode']}
        for key in metrics[0]:
            values = [m[key] for m in metrics if isinstance(m[key], (float, int))]
            if values:
                record[key] = float(np.mean(values))
                record[key + '_n'] = len(values)
        rows.append(record)
    write_json(directory / 'comparison.json', rows)
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (directory / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    from .primary_reporting import write_primary
    primary_records = [{'method': method, 'metrics': result['outputs'][method]['metrics']}
                       for result in results for method in manifest['methods']]
    primary_rows = write_primary(directory, primary_records, {
        'run_id': run_id, 'run_mode': manifest['run_mode'],
        'operating_mode': manifest['operating_mode'], 'methods': manifest['methods'],
        'critic_action': manifest['config']['critic_action'],
        'evaluator_model': manifest['config']['evaluator_model'],
        'evaluator_revision': manifest['hf_models'][manifest['config']['evaluator_model']]['revision'],
        'evaluator_version': 'title-aware-span-nli-v2',
        'thresholds': {key: manifest['config'][key] for key in
                       ('entailment_threshold', 'contradiction_threshold', 'contradiction_detection_threshold')},
        'definitions': {'faithfulness': 'supported kept claims / evaluable kept claims',
                        'unsupported_claim_rate': '(unsupported + contradicted kept claims) / evaluable kept claims',
                        'citation_precision': 'minimal sufficient atomic citation cover / cited references',
                        'citation_recall': 'supported kept claims with sufficient citations / supported kept claims',
                        'citation_f1': 'harmonic mean of citation precision and recall'}})
    if command == 'report':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figures = {'citation_precision': 'Citation precision', 'citation_recall': 'Citation recall',
                   'citation_f1': 'Citation F1', 'unsupported_claim_rate': 'Unsupported-claim rate',
                   'supported_claim_retention': 'Supported-claim retention',
                   'repair_success_rate': 'Repair success', 'false_repair_rate': 'False repair rate',
                   'citation_laundering_rate': 'Citation laundering rate',
                   'selection_latency_seconds': 'Selection latency (seconds)'}
        for metric, label in figures.items():
            present = [row for row in rows if metric in row]
            if not present:
                continue
            fig, ax = plt.subplots(figsize=(max(7, len(present) * 1.1), 4))
            ax.bar([row['method'] for row in present], [row[metric] for row in present])
            ax.set(ylabel=label + (' — automatic proxy' if metric != 'selection_latency_seconds' else ''),
                   title=f"{manifest['run_mode']} only: {len(results)} questions")
            ax.tick_params(axis='x', labelrotation=35)
            fig.tight_layout()
            stem = metric.replace('_', '-')
            for extension in ('png', 'svg', 'pdf'):
                fig.savefig(directory / f'{stem}.{extension}', dpi=180)
            plt.close(fig)
        actions = {}
        for question in results:
            for method, output in question['outputs'].items():
                for decision in output['decisions']:
                    key = (method, decision.get('action', 'UNKNOWN'))
                    actions[key] = actions.get(key, 0) + 1
        if actions:
            labels = [method + ': ' + action for method, action in actions]
            fig, ax = plt.subplots(figsize=(max(8, len(labels) * .55), 4))
            ax.bar(labels, list(actions.values()))
            ax.set(ylabel='Stored claim decision count', title=f"{manifest['run_mode']} decision categories")
            ax.tick_params(axis='x', labelrotation=65)
            fig.tight_layout()
            for extension in ('png', 'svg', 'pdf'):
                fig.savefig(directory / f'error-category-distribution.{extension}', dpi=180)
            plt.close(fig)
        before_after = [(row['method'], row.get('factual_claims_before'), row.get('factual_claims_after'))
                        for row in rows if 'factual_claims_before' in row and 'factual_claims_after' in row]
        if before_after:
            x = np.arange(len(before_after))
            fig, ax = plt.subplots(figsize=(max(7, len(x) * 1.1), 4))
            ax.bar(x - .2, [item[1] for item in before_after], width=.4, label='Before')
            ax.bar(x + .2, [item[2] for item in before_after], width=.4, label='After')
            ax.set(xticks=x, xticklabels=[item[0] for item in before_after],
                   ylabel='Mean factual claims per question', title=f"{manifest['run_mode']} claim counts")
            ax.legend()
            fig.tight_layout()
            for extension in ('png', 'svg', 'pdf'):
                fig.savefig(directory / f'before-after-claims.{extension}', dpi=180)
            plt.close(fig)
    else:
        if manifest['run_mode'] != 'benchmark':
            raise ValueError('Paper research-result insertion requires a completed manually initiated benchmark; smoke is not research evidence')
        lines = ['% Generated from ' + run_id + '; independent automatic claim proxies',
                 '\\begin{tabular}{lrrr}', 'Method & Faithfulness (\\%) & UCR (\\%) & Citation F1 (\\%) \\\\ \\hline']
        for row in primary_rows:
            values = [('N/A' if row[key] is None else f"{100 * row[key]:.1f}")
                      for key in ('faithfulness', 'unsupported_claim_rate', 'citation_f1')]
            latex_method = row['method'].replace('_', r'\_')
            lines.append(f"{latex_method} & {' & '.join(values)} \\\\")
        lines.append('\\end{tabular}')
        path = ROOT / 'paper' / 'results.tex'
        path.write_text('\n'.join(lines), encoding='utf-8')


def ragtruth(cfg, count):
    if count < 1:
        raise ValueError('Positive count required')
    from .gpu import exclusive
    from .models import HuggingFace, Ollama
    from .claims import segment
    sources = {}
    with (ROOT / 'data/ragtruth/source_info.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            sources[str(row['source_id'])] = row
    examples = []
    with (ROOT / 'data/ragtruth/response.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['split'] == 'test':
                examples.append(row)
            if len(examples) == count:
                break
    output = []
    with exclusive():
        Ollama(cfg).unload_all()
        hf = HuggingFace(cfg)
        for row in examples:
            source = sources[str(row['source_id'])]['source_info']
            text = source if isinstance(source, str) else json.dumps(source, ensure_ascii=False)
            # Overlapping bounded windows avoid silently dropping the end of sources.
            windows = [text[i:i + 1200] for i in range(0, len(text), 900)]
            claims = segment(row['response'])
            probs = hf.classify([(w, c.text) for c in claims for w in windows], cfg['evaluator_model'])
            predictions = []
            for i, claim in enumerate(claims):
                group = probs[i * len(windows):(i + 1) * len(windows)]
                unsupported = max(p['entailment'] for p in group) < cfg['entailment_threshold']
                gold = any(label['start'] < claim.end and label['end'] > claim.start for label in row['labels'])
                predictions.append({'start': claim.start, 'end': claim.end, 'predicted_hallucination': unsupported, 'gold_span_overlap': gold})
            output.append({'id': row['id'], 'claims': predictions, 'scope': 'sentence-level span-overlap evaluation; not official word-level RAGTruth score'})
    write_json(ROOT / 'results/ragtruth/predictions.json', output)
