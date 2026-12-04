"""Five independently callable citation selectors over a shared evidence graph."""
from itertools import combinations
import numpy as np
from .storage import read_json

METHODS = ['SCR', 'NCR', 'CECR', 'MEGCR', 'SCCR']
BASELINES = ['UNCHANGED', 'SEMANTIC_TOP1', 'NLI_TOP1']


def build_features(claims, docs, hf, cfg):
    atoms = [atom for claim in claims for atom in claim.atoms]
    texts = [d['text'] for d in docs]
    embeddings = np.array(hf.embeddings(atoms + texts))
    similarity = embeddings[:len(atoms)] @ embeddings[len(atoms):].T
    pairs = [(doc['text'], atom) for atom in atoms for doc in docs]
    probs = hf.classify(pairs)
    features = []
    offset = 0
    for claim in claims:
        edges = []
        for a, atom in enumerate(claim.atoms):
            for j, doc in enumerate(docs):
                edges.append({'atom': a, 'doc': doc['id'], 'similarity': float(similarity[offset + a, j]), **probs[(offset + a) * len(docs) + j]})
        features.append(edges)
        offset += len(claim.atoms)
    return features


def sufficient(selected, edges, atoms, cfg):
    return all(any(e['atom'] == a and e['doc'] in selected and e['entailment'] >= cfg['entailment_threshold'] and e['contradiction'] <= cfg['contradiction_threshold'] for e in edges) for a in range(atoms))


def minimal_set(edges, atoms, cfg):
    ids = sorted({e['doc'] for e in edges})
    for size in range(1, min(cfg['max_citations'], len(ids)) + 1):
        candidates = [list(c) for c in combinations(ids, size) if sufficient(c, edges, atoms, cfg)]
        if candidates:
            return max(candidates, key=lambda c: sum(max((e['entailment'] for e in edges if e['atom'] == a and e['doc'] in c), default=0) for a in range(atoms)))
    return []


def contrastive_edges(edges, cfg):
    accepted = []
    for edge in edges:
        negatives = [e for e in edges if e['atom'] == edge['atom'] and e['doc'] != edge['doc'] and e['entailment'] < cfg['entailment_threshold']]
        # Similarity selects the hardest non-entailing evidence, not a random negative.
        hard = max(negatives, key=lambda e: e['similarity'], default=None)
        margin = edge['entailment'] - (hard['entailment'] if hard else 0)
        if edge['entailment'] >= cfg['entailment_threshold'] and edge['contradiction'] <= cfg['contradiction_threshold'] and margin >= cfg['contrastive_margin']:
            accepted.append({**edge, 'contrastive_margin': margin, 'hard_negative_doc': hard['doc'] if hard else None})
    return accepted


def select(method, claim, edges, cfg):
    if method not in METHODS + BASELINES:
        raise ValueError(method)
    atom_count = len(claim.atoms)
    supported = sufficient(sorted({e['doc'] for e in edges}), edges, atom_count, cfg)
    existing_valid = bool(claim.citations) and sufficient(claim.citations, edges, atom_count, cfg)
    confidence = 0.0
    calibrated = False
    candidates = []
    reason = 'abstain'
    if method == 'UNCHANGED':
        candidates = claim.citations
        reason = 'baseline_unchanged'
    elif method in ['SCR', 'SEMANTIC_TOP1']:
        best = max(edges, key=lambda e: e['similarity'])
        candidates = [best['doc']] if method == 'SEMANTIC_TOP1' or best['similarity'] >= cfg['semantic_threshold'] else []
        reason = 'semantic_similarity'
    elif method in ['NCR', 'NLI_TOP1']:
        chosen = []
        for atom in range(atom_count):
            best = max((e for e in edges if e['atom'] == atom), key=lambda e: e['entailment'])
            if best['entailment'] >= cfg['entailment_threshold'] and best['contradiction'] <= cfg['contradiction_threshold']:
                chosen.append(best['doc'])
        candidates = sorted(set(chosen))
        if method == 'NLI_TOP1':
            candidates = candidates[:1]
        reason = 'nli_support'
    elif method == 'CECR':
        candidates = minimal_set(contrastive_edges(edges, cfg), atom_count, cfg)
        reason = 'hard_negative_margin'
    elif method == 'MEGCR':
        candidates = minimal_set(edges, atom_count, cfg)
        reason = 'minimum_evidence_cover'
    elif existing_valid:
        candidates = claim.citations
        reason = 'preserve_valid_citations'
    else:
        filtered = edges if cfg['ablation'] == 'no_contrastive' else contrastive_edges(edges, cfg)
        if cfg['ablation'] != 'no_semantic':
            filtered = [e for e in filtered if e['similarity'] >= cfg['semantic_threshold']]
        if cfg['ablation'] == 'no_graph':
            filtered = sorted(filtered, key=lambda e: -e['entailment'])[:1]
        candidates = minimal_set(filtered, atom_count, cfg)
        if candidates:
            confidence = min(max(e['entailment'] * (1 - e['contradiction']) for e in filtered if e['atom'] == a and e['doc'] in candidates) for a in range(atom_count))
            if cfg.get('calibration'):
                cal = read_json(cfg['calibration'])
                confidence = float(np.interp(confidence, cal['x'], cal['y']))
                calibrated = True
            threshold = 0 if cfg['ablation'] == 'no_selective' else cfg['selective_threshold']
            if confidence < threshold:
                candidates = []
                reason = 'selective_abstention'
            else:
                reason = 'calibrated_selective_repair' if calibrated else 'uncalibrated_selective_repair'
    # Abstention preserves original citations; unsupported claims are flagged separately.
    known_ids = {e['doc'] for e in edges}
    # Invalid references cannot be retained by an abstention decision.
    original_known = [i for i in claim.citations if i in known_ids]
    output = candidates if candidates else original_known
    if len(original_known) != len(claim.citations) and not candidates:
        reason = 'reject_invalid_reference'
    return {'citations': output, 'changed': output != claim.citations, 'unsupported': not supported, 'existing_valid': existing_valid, 'reason': reason, 'confidence': confidence, 'calibrated': calibrated}
