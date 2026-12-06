"""Separate focused-span evaluator replay of stored, completed development runs."""
import re
from pathlib import Path

from .claims import Claim
from .evaluation import evaluate
from .factual import focused_nli_premise
from .models import HuggingFace
from .primary_reporting import write_primary
from .storage import ROOT, read_json, write_json, file_digest


def replay(run_id: str, root: Path = ROOT):
    directory = root / 'results' / run_id
    manifest = read_json(directory / 'manifest.json')
    checkpoint = read_json(directory / 'checkpoint.json')
    if checkpoint.get('status') != 'complete':
        raise ValueError('Only completed stored runs may be replayed')
    cfg = manifest['config']
    hf = HuggingFace(cfg)
    results = []
    for path in sorted((directory / 'questions').glob('*.json')):
        row = read_json(path)
        if 'initial' not in row:
            continue
        results.append(row)
    if len(results) != len(checkpoint['completed']):
        raise ValueError('Stored question count differs from checkpoint')
    output = directory / 'independent-evaluator-v3'
    if (output / 'primary_metrics.json').exists():
        raise FileExistsError('Versioned evaluator output already exists')
    records, claim_audit = [], []
    for result in results:
        claims = [Claim(**value) for value in result['initial']['claims']]
        docs = result['docs']
        selected = [(atom, doc, focused_nli_premise(atom, doc))
                    for claim in claims for atom in claim.atoms for doc in docs]
        probs = hf.classify([(span['premise'], atom) for atom, _, span in selected], cfg['evaluator_model'])
        for method, value in result['outputs'].items():
            metric = evaluate(result['initial']['answer'], value['answer'], claims,
                              value['decisions'], docs, probs, cfg)
            records.append({'id': result['id'], 'method': method, 'metrics': metric})
        offset = 0
        for claim in claims:
            atom_rows = []
            for atom in claim.atoms:
                evidence = []
                for doc in docs:
                    _, _, span = selected[offset]
                    evidence.append({'doc': doc['id'], 'source_id': doc.get('source_id'),
                                     'span': span, 'probabilities': probs[offset]})
                    offset += 1
                atom_rows.append({'text': atom, 'evidence': evidence})
            claim_audit.append({'question_id': result['id'], 'claim_id': claim.id,
                                'claim': claim.text, 'citations': claim.citations,
                                'coreference_warning': bool(re.search(r'\b(?:this|that|its|their|his|her)\b', claim.text, re.I)),
                                'atoms': atom_rows})
    write_json(output / 'claim_audit.json', {'protocol': 'focused-span-independent-nli-v3',
                                            'records': claim_audit})
    write_json(output / 'per_method.json', {'protocol': 'focused-span-independent-nli-v3',
                                           'records': records})
    primary = write_primary(output, records, {'scope': 'stored 10-question development run, focused-span independent NLI proxy; not official ALCE',
                    'status': 'separate evaluator v3 diagnostic', 'evaluator_model': cfg['evaluator_model'],
                    'evaluator_version': 'focused-span-independent-nli-v3',
                    'operating_mode': manifest['operating_mode'], 'methods': manifest['methods'],
                    'critic_action': cfg['critic_action'],
                    'source_manifest_sha256': file_digest(directory / 'manifest.json'),
                    'source_checkpoint_sha256': file_digest(directory / 'checkpoint.json')})
    return {'output': str(output), 'questions': len(results), 'primary': primary}
