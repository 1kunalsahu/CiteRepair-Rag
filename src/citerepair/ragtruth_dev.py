"""Bounded RAGTruth train-only development check; no test-label access for tuning."""
import json
import re
from collections import Counter
from pathlib import Path

from .claims import segment
from .factual import nli_premise
from .models import HuggingFace, nli_tokenizer
from .ragtruth_eval import score
from .storage import ROOT, file_digest, write_json


def select_development(rows, per_group=10):
    """Predeclared deterministic strata with distinct source IDs."""
    groups = {'clean': [], 'unsupported': [], 'contradicted': [], 'implicit_true': []}
    used = set()
    for row in rows:
        if row['split'] != 'train' or str(row['source_id']) in used:
            continue
        labels = row['labels']
        group = ('implicit_true' if any(x.get('implicit_true') for x in labels) else
                 'contradicted' if any('Conflict' in x.get('label_type', '') for x in labels) else
                 'unsupported' if labels else 'clean')
        if len(groups[group]) < per_group:
            groups[group].append(row)
            used.add(str(row['source_id']))
    if any(len(group) != per_group for group in groups.values()):
        raise ValueError('Insufficient source-disjoint RAGTruth train examples')
    return [row for group in groups.values() for row in group]


def _windows(source, claim, tokenizer, budget=4):
    """Rank fixed source windows without looking at gold hallucination spans."""
    words = set(re.findall(r'\w+', claim.lower()))
    candidates = []
    for start in range(0, len(source), 700):
        chunk = source[start:start + 900]
        if not chunk.strip():
            continue
        premise = nli_premise(claim, {'text': chunk})['premise']
        if len(tokenizer(premise, claim, truncation=False)['input_ids']) > 512:
            continue
        overlap = len(words & set(re.findall(r'\w+', premise.lower())))
        candidates.append((overlap, -start, premise))
    return [x[2] for x in sorted(candidates, reverse=True)[:budget]]


def run(output: Path, cfg: dict, root: Path = ROOT, per_group=10):
    response_path = root / 'data/ragtruth/response.jsonl'
    source_path = root / 'data/ragtruth/source_info.jsonl'
    with response_path.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    selected = select_development(rows, per_group)
    selected_ids = {str(row['source_id']) for row in selected}
    with source_path.open(encoding='utf-8') as handle:
        sources = {str(row['source_id']): row for line in handle
                   if (row := json.loads(line)) and str(row['source_id']) in selected_ids}
    hf = HuggingFace(cfg)
    tokenizer = nli_tokenizer(cfg['evaluator_model'])
    predictions = []
    diagnostics = []
    for row in selected:
        source = sources[str(row['source_id'])]['source_info']
        if not isinstance(source, str):
            source = json.dumps(source, ensure_ascii=False)
        claims = segment(row['response'])
        pairs, bounds = [], []
        for claim in claims:
            windows = _windows(source, claim.text, tokenizer)
            bounds.append((len(pairs), len(pairs) + len(windows)))
            pairs.extend((window, claim.text) for window in windows)
        probabilities = hf.classify(pairs, cfg['evaluator_model']) if pairs else []
        decisions = []
        for claim, (start, end) in zip(claims, bounds, strict=True):
            group = probabilities[start:end]
            maximum = max((p['entailment'] for p in group), default=0.0)
            decisions.append({'start': claim.start, 'end': claim.end,
                              'predicted_hallucination': maximum < cfg['entailment_threshold'],
                              'max_entailment': maximum})
        predictions.append({'id': row['id'], 'claims': decisions})
        diagnostics.append({'id': row['id'], 'source_id': row['source_id'], 'split': row['split'],
                            'label_types': [label.get('label_type') for label in row['labels']],
                            'implicit_true': any(label.get('implicit_true') for label in row['labels']),
                            'claims': decisions})
    tasks = {str(k): v['task_type'] for k, v in sources.items()}
    report = score(rows, predictions, tasks, split='train')
    report.update({'protocol': 'ragtruth-train-development-v1', 'split': 'train',
                   'response_sha256': file_digest(response_path),
                   'source_sha256': file_digest(source_path), 'evaluator_model': cfg['evaluator_model'],
                   'threshold': cfg['entailment_threshold'], 'evidence_windows_per_claim': 4,
                   'cohort': diagnostics, 'label_type_counts': dict(Counter(
                       label.get('label_type') for row in selected for label in row['labels'])),
                   'implicit_true_cases': sum(any(label.get('implicit_true') for label in row['labels']) for row in selected),
                   'interpretation': 'Sentence-overlap proxy; implicit_true is not a safe-removal label.'})
    write_json(output, report)
    return report
