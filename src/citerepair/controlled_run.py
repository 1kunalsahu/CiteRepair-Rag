"""Manual, bounded FEVER development experiment; never a natural ASQA result."""
from collections import Counter
from pathlib import Path
from time import perf_counter

from .claims import Claim, render
from .eacr import classify_claim, recover_evidence
from .controlled_edit import propose
from .evaluation import evaluate
from .factual import nli_premise
from .models import HuggingFace
from .repair import build_features, select, verify_joint_selection
from .storage import code_digest, digest, file_digest, read_json, write_json

METHODS = ('UNCHANGED', 'SCCR', 'CECR', 'MEGCR', 'EACR_CITATION',
           'EACR_CRITIC_REMOVE', 'EACR_CRITIC_REPAIR', 'EACR_FULL',
           'EACR_SINGLE_SOURCE_EXPERIMENTAL')


def run(dataset: Path, destination: Path, cfg: dict, *, limit: int = 100):
    """Execute matched methods on <=100 source claims, retaining every example."""
    data = read_json(dataset)
    if data.get('protocol') != 'controlled-corruption-v2':
        raise ValueError('Controlled dataset protocol mismatch')
    examples = data['examples']
    source_ids = {str(row['source_id']) for row in examples}
    if len(source_ids) > limit or limit > 100:
        raise ValueError('Development source limit exceeded')
    identity = {'protocol': 'controlled-fever-development-v2',
                'dataset_sha256': file_digest(dataset), 'config_sha256': digest(cfg),
                'source_code_sha256': code_digest(), 'methods': list(METHODS)}
    manifest_path = destination / 'manifest.json'
    if manifest_path.exists() and read_json(manifest_path) != identity:
        raise RuntimeError('Controlled run manifest integrity failure; choose a new output directory')
    if not manifest_path.exists():
        write_json(manifest_path, identity)
    hf = HuggingFace(cfg)
    records = []
    started = perf_counter()
    for index, row in enumerate(examples):
        checkpoint = destination / 'questions' / f'{index:04d}.json'
        input_digest = digest({'row': row, 'manifest': identity})
        if checkpoint.exists():
            previous = read_json(checkpoint)
            if previous.get('input_sha256') != input_digest or set(previous.get('outputs', {})) != set(METHODS):
                raise RuntimeError(f'Controlled checkpoint integrity failure at {index}')
            records.append(previous)
            continue
        if not row['docs'] or len(row['docs']) > 2:
            raise ValueError('Evidence budget must be one or two documents')
        text = row['corrupted_claim']
        citations = row['corrupted_citations']
        source = text + ''.join(f'[{i}]' for i in citations)
        claim = Claim(0, 0, len(source), source, text, citations, [text])
        docs = row['docs']
        features = build_features([claim], docs, hf, cfg)[0]
        probabilities = hf.classify([(nli_premise(text, doc)['premise'], text)
                                     for doc in docs], cfg['evaluator_model'])
        recovery = sorted(docs, key=lambda doc: next(
            (edge['entailment'] for edge in features if edge['doc'] == doc['id']), 0), reverse=True)
        experimental_edit = None
        outputs = {}
        for method in METHODS:
            selector = cfg.get('eacr_selector', 'SCCR') if method.startswith('EACR_') else method
            decision = select(selector, claim, features, cfg)
            if selector in ('SCCR', 'MEGCR') or method.startswith('EACR_'):
                decision = verify_joint_selection(decision, claim, docs, hf, cfg)
            if method.startswith('EACR_'):
                state = classify_claim(claim, decision, features, docs, cfg)
                state['recovery'] = recover_evidence(claim, features, docs, cfg)
                # Existing two-source evidence/edit gate is intentionally retained.
                state['edit_outcome'] = 'abstained'
                state['edit_reason'] = ('two_independent_quoted_conflicts_required'
                                        if state['state'] == 'CONTRADICTED' else
                                        'no_corroborated_conflict_or_support_anchor')
                decision['eacr'] = state
                if method == 'EACR_SINGLE_SOURCE_EXPERIMENTAL' and not state['state'].startswith('SUPPORTED_'):
                    if experimental_edit is None:
                        experimental_edit = propose(claim, recovery, hf, cfg)
                    state['single_source_edit'] = experimental_edit
                    if experimental_edit['accepted']:
                        candidate = experimental_edit['proposal']
                        decision['replacement_claim'] = candidate['corrected_claim']
                        decision['citations'] = [candidate['doc']]
                        state['edit_outcome'] = 'minimal_correction'
                        state['edit_reason'] = experimental_edit['reason']
            final = render(source, [claim], [decision])
            evaluated_claim = claim
            evaluated_probs = probabilities
            if decision.get('replacement_claim'):
                corrected = decision['replacement_claim']
                evaluated_claim = Claim(0, 0, len(final), final, corrected,
                                        decision['citations'], [corrected])
                evaluated_probs = hf.classify([(nli_premise(corrected, doc)['premise'], corrected)
                                               for doc in docs], cfg['evaluator_model'])
            metric = evaluate(source, final, [evaluated_claim], [decision], docs, evaluated_probs, cfg)
            outputs[method] = {'answer': final, 'decision': decision,
                               'primary': {key: metric[key] for key in ('faithfulness', 'unsupported_claim_rate', 'citation_f1')},
                               'counts': metric['counts'], 'per_claim': metric['claims']}
        records.append({'index': index, 'source_id': row['source_id'], 'type': row['type'],
                        'input_sha256': input_digest,
                        'before_claim': text, 'original_supported_claim': row['original_claim'],
                        'before_citations': citations, 'docs': docs,
                        'published_label_origin': row['published_label_origin'],
                        'mutation_check': row.get('content_check'), 'outputs': outputs})
        # Atomic checkpoints make long local inference recoverable without losing traces.
        write_json(checkpoint, records[-1])
        write_json(destination / 'checkpoint.json', {'manifest_sha256': file_digest(manifest_path),
                                                     'requested': len(examples), 'completed': len(records),
                                                     'status': 'complete' if len(records) == len(examples) else 'partial'})
    table = []
    for method in METHODS:
        counts = Counter()
        states, reasons = Counter(), Counter()
        for record in records:
            out = record['outputs'][method]
            counts.update(out['counts'])
            state = out['decision'].get('eacr', {})
            if state:
                states[state['state']] += 1
                reasons[state['edit_reason']] += 1
        kept = counts['kept']
        precision = counts['correct_citations'] / counts['citations'] if counts['citations'] else None
        recall = counts['supported_cited'] / counts['supported_kept'] if counts['supported_kept'] else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else 0.0)
        table.append({'method': method, 'faithfulness': counts['supported_kept'] / kept if kept else None,
                      'ucr': (counts['unsupported_kept'] + counts['contradicted_kept']) / kept if kept else None,
                      'citation_f1': f1, 'counts': dict(counts), 'states': dict(states), 'edit_gate_reasons': dict(reasons)})
    summary = {'protocol': 'controlled-fever-development-v2', 'evaluator_protocol': 'independent-nli-v2',
               'source_dataset_sha256': file_digest(dataset), 'config_sha256': digest(cfg),
               'source_code_sha256': identity['source_code_sha256'],
               'source_claims': len(source_ids), 'examples': len(records), 'methods': list(METHODS),
               'primary_metrics_are_controlled_proxy_only': True, 'primary': table,
               'variant_counts': dict(Counter(row['type'] for row in records)),
               'elapsed_seconds': perf_counter() - started}
    write_json(destination / 'summary.json', summary)
    return summary
