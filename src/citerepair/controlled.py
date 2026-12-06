"""Reproducible controlled corruption from independently verified supported claims.

The caller must supply authentic support labels and candidate distractors. Model
checks reject distractors that could support the original claim. Corrupted
content is stored separately from original text and never treated as natural
ASQA or RAGTruth performance.
"""
import re
import random
from pathlib import Path

from .critic import lexical_support_anchor
from .claims import segment
from .factual import nli_premise
from .models import HuggingFace
from .storage import ROOT, read_json, write_json, file_digest


def variants(claim: str, gold_id: int, wrong_id: int, seed: int):
    rng = random.Random(seed)
    prefix = [
        ('correct_citation', claim, [gold_id]),
        ('wrong_citation', claim, [wrong_id]),
        ('missing_citation', claim, []),
        ('irrelevant_evidence_injection', claim, [gold_id, wrong_id]),
        ('insufficient_evidence', claim, [wrong_id]),
    ]
    entity = next((m for m in re.finditer(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', claim)
                   if m.group().split()[0] not in {'The', 'A', 'An', 'In', 'On', 'At', 'This'}), None)
    if entity:
        prefix.append(('entity_replacement', claim[:entity.start()] + 'Borealis' + claim[entity.end():], [gold_id]))
    years = [match for match in re.finditer(r'\b(?:1[0-9]{3}|20[0-9]{2})\b', claim)
             if not (re.search(r'\b[A-Z][\w-]*\s*$', claim[:match.start()]) and
                     re.match(r'\s+[A-Z][\w-]*', claim[match.end():]))]
    if years:
        match = rng.choice(years)
        prefix.append(('date_corruption', claim[:match.start()] + str(int(match.group()) + 1) + claim[match.end():], [gold_id]))
    numbers = [match for match in re.finditer(r'\b\d+(?:[.,]\d+)?\b', claim)
               if not any(year.span() == match.span() for year in years)
               and not (re.search(r'\b[A-Z][\w-]*\s*$', claim[:match.start()]) and
                        re.match(r'\s+[A-Z][\w-]*', claim[match.end():]))]
    if numbers:
        match = rng.choice(numbers)
        original = match.group()
        replacement = str(int(original) + 1) if original.isdigit() else original + '1'
        prefix.append(('numerical_corruption', claim[:match.start()] + replacement + claim[match.end():], [gold_id]))
    auxiliary = re.search(r'\b(is|are|was|were|has|have|had|did|can|will)\b', claim, re.I)
    if auxiliary:
        marker = '' if re.match(r'\s+not\b', claim[auxiliary.end():], re.I) else ' not'
        if marker:
            prefix.append(('negation_corruption', claim[:auxiliary.end()] + marker + claim[auxiliary.end():], [gold_id]))
    for old, new in [('won', 'lost'), ('founded', 'destroyed'), ('born', 'died'),
                     ('married', 'divorced'), ('released', 'cancelled')]:
        match = re.search(r'\b' + old + r'\b', claim, re.I)
        if match:
            prefix.append(('relation_corruption', claim[:match.start()] + new + claim[match.end():], [gold_id]))
            break
    return [{'type': kind, 'original_claim': claim, 'corrupted_claim': changed,
             'original_citations': [gold_id], 'corrupted_citations': citations,
             'seed': seed} for kind, changed, citations in prefix]


def build(source: Path, destination: Path, cfg: dict, root: Path = ROOT):
    examples = read_json(source)
    hf = HuggingFace(cfg)
    output, skipped = [], []
    prepared = []
    distractor_pairs = []
    for row in examples:
        if (row.get('verified_supported') is not True or
                not row.get('published_label_origin') or not row.get('gold_citations')):
            raise ValueError('Every source claim needs authentic support-label provenance')
        claim = row['claim']
        docs = row['docs']
        claims = segment(claim)
        if len(claims) != 1:
            raise ValueError('Controlled corruption requires one atomic original claim')
        gold = row['gold_citations'][0]
        gold_doc = next((doc for doc in docs if doc['id'] == gold), None)
        if gold_doc is None:
            raise ValueError('Gold citation missing from supplied evidence')
        candidate_docs = [doc for doc in docs if doc['id'] not in row['gold_citations']
                          and not lexical_support_anchor(claims[0], doc)]
        if not candidate_docs:
            skipped.append({'id': row['id'], 'reason': 'no_candidate_distractor'})
            continue
        candidate_docs.sort(key=lambda doc: doc['id'])
        start = len(distractor_pairs)
        distractor_pairs.extend((nli_premise(claim, doc)['premise'], claim) for doc in candidate_docs)
        prepared.append((row, gold_doc, candidate_docs, start, len(distractor_pairs)))
    repair = hf.classify(distractor_pairs, cfg['nli_model']) if distractor_pairs else []
    independent = hf.classify(distractor_pairs, cfg['evaluator_model']) if distractor_pairs else []
    pending = []
    mutation_pairs = []
    for row, gold_doc, candidate_docs, start, end in prepared:
        claim = row['claim']
        safe = [(doc, a, b) for doc, a, b in zip(candidate_docs, repair[start:end], independent[start:end], strict=True)
                if a['entailment'] < cfg['entailment_threshold']
                and b['entailment'] < cfg['entailment_threshold']]
        if not safe:
            skipped.append({'id': row['id'], 'reason': 'no_dual_verifier_non_support'})
            continue
        doc, repair_prob, independent_prob = safe[0]
        gold_premise = nli_premise(claim, gold_doc)['premise']
        for item in variants(claim, row['gold_citations'][0], doc['id'], cfg['seed']):
            if item['corrupted_claim'] != claim:
                mutation_index = len(mutation_pairs)
                mutation_pairs.append((gold_premise, item['corrupted_claim']))
            else:
                mutation_index = None
            pending.append((row, item, gold_doc, doc, repair_prob, independent_prob, mutation_index))
    mutation_repair = hf.classify(mutation_pairs, cfg['nli_model']) if mutation_pairs else []
    mutation_independent = hf.classify(mutation_pairs, cfg['evaluator_model']) if mutation_pairs else []
    for row, item, gold_doc, doc, repair_prob, independent_prob, mutation_index in pending:
        if mutation_index is not None:
            altered_repair = mutation_repair[mutation_index]
            altered_independent = mutation_independent[mutation_index]
            if (altered_repair['entailment'] >= cfg['entailment_threshold'] or
                    altered_independent['entailment'] >= cfg['entailment_threshold']):
                skipped.append({'id': row['id'], 'reason': 'alteration_still_supported',
                                'type': item['type']})
                continue
            item['content_check'] = {'repair': altered_repair,
                                     'independent': altered_independent,
                                     'scope': 'machine-checked mutation, not a human false-claim label'}
        output.append({**item, 'source_id': row['id'],
                       'docs': [gold_doc, doc] if item['type'] != 'insufficient_evidence' else [doc],
                       'gold_page_id': row['gold_page_id'],
                       'gold_line_id': row['gold_line_id'],
                       'evidence_budget': 2 if item['type'] != 'insufficient_evidence' else 1,
                       'published_label_origin': row['published_label_origin'],
                       'distractor_check': {'repair': repair_prob, 'independent': independent_prob,
                                            'scope': 'machine-checked non-support, not a human negative label'}})
    write_json(destination, {'protocol': 'controlled-corruption-v2',
                             'source_sha256': file_digest(source), 'seed': cfg['seed'],
                             'natural_benchmark': False, 'examples': output,
                             'skipped': skipped})
    return destination
