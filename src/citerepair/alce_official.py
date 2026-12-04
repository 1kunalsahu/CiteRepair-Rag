"""ALCE input adapter and guarded invocation of the original evaluator."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .storage import ROOT, read_json, write_json

SOURCE = 'https://github.com/princeton-nlp/ALCE/blob/main/eval.py'


def export(run_id: str, root: Path = ROOT, references: dict | None = None) -> dict[str, Path]:
    folder = root / 'results' / run_id
    manifest = read_json(folder / 'manifest.json')
    checkpoint = read_json(folder / 'checkpoint.json')
    if manifest['run_mode'] != 'benchmark' or checkpoint['status'] != 'complete':
        raise ValueError('Official ALCE export requires a completed manually initiated benchmark')
    if manifest['dataset'] not in ('asqa', 'eli5'):
        raise ValueError('Official ALCE supports the ASQA/ELI5 source protocol here')
    dataset = references if references is not None else {r['id']: r for r in read_json(root / 'data' / (manifest['dataset'] + '.json'))}
    questions = [read_json(p) for p in sorted((folder / 'questions').glob('*.json'))]
    if len(questions) != len(checkpoint['completed']):
        raise ValueError('Result count does not match checkpoint')
    methods = manifest['methods']
    exported = {}
    for method in methods:
        rows = []
        for question in questions:
            reference = dataset[str(question['id'])]
            answer = question['outputs'][method]['answer']
            if '\n' in answer:
                raise ValueError('ALCE eval.py truncates at first newline; export refuses lossy answers')
            docs = question['docs']
            if [d['id'] for d in docs] != list(range(1, len(docs) + 1)):
                raise ValueError('ALCE citations must use contiguous 1-based displayed document IDs')
            rows.append({'question': question['question'], 'output': answer,
                         'docs': [{'title': d.get('title', ''), 'text': d['text']} for d in docs],
                         'qa_pairs': reference.get('qa_pairs'),
                         'answer': reference.get('reference', '')})
        path = folder / 'official-alce' / (method + '.json')
        write_json(path, {'config': {'source': SOURCE, 'run_id': run_id, 'method': method,
                                    'retrieval_scope': 'ALCE supplied top-100 candidate pool reranked locally'},
                          'data': rows})
        exported[method] = path
    return exported


def run_str_em(input_file: Path, alce_repo: Path, root: Path = ROOT):
    """Run ALCE's own light STR-EM path on a manually exported benchmark."""
    input_file = input_file.resolve()
    if not input_file.is_relative_to((root / 'results').resolve()):
        raise ValueError('Input must be a project result export')
    source = alce_repo / 'eval.py'
    if not source.exists() or not (alce_repo / 'utils.py').exists():
        raise FileNotFoundError('Provide an inspected checkout of the official ALCE repository')
    data = read_json(input_file)
    if data.get('config', {}).get('source') != SOURCE:
        raise ValueError('Input is not an ALCE-compatible project export')
    # No --citations, --qa or --mauve: those invoke large models or other
    # protocols. The original eval.py still computes length and STR-EM.
    subprocess.run([sys.executable, str(source), '--f', str(input_file), '--no_rouge'],
                   cwd=alce_repo, check=True)
    score = read_json(Path(str(input_file) + '.score'))
    write_json(input_file.with_suffix('.str-em.json'),
               {'source': SOURCE, 'metric_scope': 'official ALCE length and STR-EM only; no AutoAIS citation score',
                'score': score})
    return score


def require_autoais_cuda_fit():
    raise RuntimeError('Official ALCE AutoAIS uses google/t5_xxl_true_nli_mixture. Full CUDA placement is not verified within the RTX 4050 6 GB limit; CPU offloading is forbidden by project policy. Citation metrics remain pending, not proxy-equivalent.')
