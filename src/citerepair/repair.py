"""Five independently callable citation selectors over a shared evidence graph."""
from itertools import combinations
import numpy as np
from .storage import read_json
from .factual import assess, nli_premise, verified_perturbation, joint_nli_premise
from .retrieval import tokens

CORE_METHODS = ['SCR', 'NCR', 'CECR', 'MEGCR', 'SCCR']
EACR_METHODS = ['EACR_CITATION', 'EACR_CRITIC_REMOVE', 'EACR_CRITIC_REPAIR', 'EACR_FULL']
METHODS = CORE_METHODS + ['SCCR_LITE', 'SCCR_FULL', 'SCCR_CRITIC', 'SCCR_CRITIC_EXPERIMENTAL'] + EACR_METHODS
BASELINES = ['UNCHANGED', 'SEMANTIC_TOP1', 'NLI_TOP1', 'KEYWORD_TOP1',
             'KEYWORD_SEMANTIC_INSPIRED', 'ALCE_POSTHOC_INSPIRED',
             'BERTSCORE_INSPIRED', 'LLM_SELECT_INSPIRED', 'CRITIC_DELETE_INSPIRED']
ABLATIONS = ['none', 'no_dense', 'no_rerank', 'no_semantic', 'no_contrastive',
             'no_nli', 'no_factual_mismatch', 'no_graph', 'no_selective',
             'no_atomic', 'no_hallucination', 'evidence_contrast_only',
             'claim_perturbation_only']


def factual_mismatch(claim, evidence):
    return assess(claim, evidence)['mismatch']


def build_features(claims, docs, hf, cfg):
    atoms = [atom for claim in claims for atom in claim.atoms]
    texts = [d['text'] for d in docs]
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf = vectorizer.fit_transform(atoms + texts)
        tfidf_similarity = (tfidf[:len(atoms)] @ tfidf[len(atoms):].T).toarray()
    except ValueError as error:
        if 'empty vocabulary' not in str(error):
            raise
        tfidf_similarity = np.zeros((len(atoms), len(texts)))
    embeddings = np.array(hf.embeddings(atoms + texts))
    similarity = embeddings[:len(atoms)] @ embeddings[len(atoms):].T
    ordered = [(atom, doc) for atom in atoms for doc in docs]
    spans = [nli_premise(atom, doc) for atom, doc in ordered]
    pairs = [(span['premise'], atom) for (atom, _), span in zip(ordered, spans, strict=True)]
    probs = hf.classify(pairs)
    perturbations = [verified_perturbation(atom, span['text']) for (atom, _), span in zip(ordered, spans, strict=True)]
    perturbation_indices = [i for i, value in enumerate(perturbations) if value is not None]
    perturbation_probs = hf.classify([(spans[i]['premise'], perturbations[i]) for i in perturbation_indices]) if perturbation_indices else []
    perturbation_by_index = {i: p for i, p in zip(perturbation_indices, perturbation_probs, strict=True)}
    features = []
    offset = 0
    for claim in claims:
        edges = []
        for a, atom in enumerate(claim.atoms):
            for j, doc in enumerate(docs):
                span = spans[(offset + a) * len(docs) + j]
                factual = assess(atom, span['text'])
                atom_words, evidence_words = set(tokens(atom)), set(tokens(doc['text']))
                keyword_score = len(atom_words & evidence_words) / max(1, len(atom_words))
                pair_index = (offset + a) * len(docs) + j
                altered = perturbation_by_index.get(pair_index)
                edges.append({'atom': a, 'doc': doc['id'], 'similarity': float(similarity[offset + a, j]),
                              'keyword_score': keyword_score, 'tfidf_score': float(tfidf_similarity[offset + a, j]),
                              'factual_mismatch': factual['mismatch'], 'factual': factual,
                              'evidence_span': {'start': span['start'], 'end': span['end']},
                              'perturbation_margin': (probs[pair_index]['entailment'] - altered['entailment']) if altered else None,
                              **probs[pair_index]})
        features.append(edges)
        offset += len(claim.atoms)
    return features


def sufficient(selected, edges, atoms, cfg):
    return all(any(e['atom'] == a and e['doc'] in selected and edge_sufficient(e, cfg) for e in edges) for a in range(atoms))


def edge_sufficient(edge, cfg):
    if cfg.get('ablation') == 'no_nli':
        return edge['similarity'] >= cfg['semantic_threshold'] and (cfg.get('ablation') == 'no_factual_mismatch' or not edge.get('factual', {}).get('conflicts'))
    return (edge['entailment'] >= cfg['entailment_threshold']
            and edge['contradiction'] <= cfg['contradiction_threshold']
            and (cfg.get('ablation') == 'no_factual_mismatch' or not edge.get('factual', {}).get('conflicts')))


def minimal_set(edges, atoms, cfg):
    ids = sorted({e['doc'] for e in edges})
    choices = []
    for size in range(1, min(cfg['max_citations'], len(ids)) + 1):
        choices.extend(list(c) for c in combinations(ids, size) if sufficient(c, edges, atoms, cfg))
    def objective(selected):
        risks = []
        for atom in range(atoms):
            valid = [e for e in edges if e['atom'] == atom and e['doc'] in selected and edge_sufficient(e, cfg)]
            risks.append(min(1 - e['entailment'] + e['contradiction'] + e.get('factual_mismatch', 0) for e in valid))
        return len(selected) + cfg.get('graph_risk_lambda', .5) * sum(risks) / atoms
    return min(choices, key=lambda c: (objective(c), c), default=[])


def contrastive_edges(edges, cfg):
    def score(edge):
        return (cfg.get('contrastive_alpha', .60) * edge['entailment']
                + cfg.get('contrastive_beta', .20) * edge['similarity']
                - cfg.get('contrastive_gamma', .15) * edge['contradiction']
                - (0 if cfg.get('ablation') == 'no_factual_mismatch' else cfg.get('contrastive_delta', .30) * edge.get('factual_mismatch', 0)))
    accepted = []
    for edge in edges:
        negatives = [e for e in edges if e['atom'] == edge['atom'] and e['doc'] != edge['doc']
                     and (e['entailment'] < cfg['entailment_threshold'] or e.get('factual', {}).get('conflicts'))]
        # Similarity selects the hardest non-entailing evidence, not a random negative.
        hard = max(negatives, key=lambda e: e['similarity'], default=None)
        margin = score(edge) - (score(hard) if hard else 0)
        perturbation = edge.get('perturbation_margin')
        evidence_ok = hard is not None and margin >= cfg['contrastive_margin']
        perturbation_ok = perturbation is not None and perturbation >= cfg['contrastive_margin']
        mode = cfg.get('ablation', 'none')
        accepted_margin = (perturbation_ok if mode == 'claim_perturbation_only' else
                           evidence_ok if mode == 'evidence_contrast_only' else
                           evidence_ok and perturbation_ok if hard is not None and perturbation is not None else
                           evidence_ok or perturbation_ok)
        if edge_sufficient(edge, cfg) and accepted_margin:
            accepted.append({**edge, 'contrastive_score': score(edge), 'contrastive_margin': margin, 'hard_negative_doc': hard['doc'] if hard else None})
    return accepted


def verify_joint_selection(decision, claim, docs, hf, cfg):
    """Check that a multi-source set jointly supports the full source claim."""
    if len(decision['citations']) <= 1:
        return {**decision, 'joint_evidence_verified': None}
    by_id = {doc['id']: doc for doc in docs}
    if any(i not in by_id for i in decision['citations']):
        raise ValueError('Joint verification received an unknown citation ID')
    from .models import nli_tokenizer
    selection = joint_nli_premise(claim.text, [by_id[i] for i in decision['citations']],
                                  nli_tokenizer(cfg['nli_model']))
    if not selection['available'] or not selection.get('coverage_complete', False):
        original = [i for i in claim.citations if i in by_id]
        return {**decision, 'citations': original if decision['changed'] else decision['citations'],
                'changed': (original != claim.citations) if decision['changed'] else decision['changed'],
                'reason': 'defer_joint_evidence_span_incomplete',
                'joint_evidence_verified': False, 'joint_evidence_selection': selection}
    probability = hf.classify([(selection['premise'], claim.text)], cfg['nli_model'])[0]
    verified = probability['entailment'] >= cfg['entailment_threshold'] and probability['contradiction'] <= cfg['contradiction_threshold']
    if verified:
        return {**decision, 'joint_evidence_verified': True, 'joint_probabilities': probability,
                'joint_evidence_selection': selection}
    # Defer a proposed multi-source repair rather than laundering incomplete evidence.
    if decision['changed']:
        original = [i for i in claim.citations if i in by_id]
        return {**decision, 'citations': original, 'changed': original != claim.citations,
                'reason': 'defer_joint_evidence_unverified', 'joint_evidence_verified': False,
                'joint_probabilities': probability, 'joint_evidence_selection': selection}
    return {**decision, 'joint_evidence_verified': False, 'joint_probabilities': probability,
            'joint_evidence_selection': selection}


def select(method, claim, edges, cfg):
    if method not in METHODS + BASELINES:
        raise ValueError(method)
    if method in ('SCCR_CRITIC', 'SCCR_CRITIC_EXPERIMENTAL') or method in EACR_METHODS:
        method = 'SCCR'
    if not edges or not claim.atoms:
        raise ValueError('Citation selection requires atomic claims and evidence edges')
    atom_count = len(claim.atoms)
    known_ids = {e['doc'] for e in edges}
    original_known = [i for i in claim.citations if i in known_ids]
    supported = sufficient(known_ids, edges, atom_count, cfg)
    existing_valid = bool(claim.citations) and set(claim.citations) <= known_ids and sufficient(claim.citations, edges, atom_count, cfg)
    strong_contradiction = any(e.get('factual', {}).get('conflicts') or
                               (e['contradiction'] >= cfg.get('contradiction_detection_threshold', .75)
                                and e.get('factual', {}).get('shared_entities')
                                and e.get('factual', {}).get('shared_relations')) for e in edges)
    status = 'conflicting' if supported and strong_contradiction else ('supported' if supported else ('contradicted' if strong_contradiction else 'insufficient'))
    confidence = 0.0
    calibrated = False
    candidates = []
    reason = 'abstain'
    if method in ('UNCHANGED', 'CRITIC_DELETE_INSPIRED'):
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
    elif method in ('KEYWORD_TOP1', 'KEYWORD_SEMANTIC_INSPIRED', 'ALCE_POSTHOC_INSPIRED', 'BERTSCORE_INSPIRED'):
        if method == 'KEYWORD_TOP1':
            score = lambda edge: edge.get('keyword_score', 0)
        elif method == 'KEYWORD_SEMANTIC_INSPIRED':
            score = lambda edge: .5 * edge.get('keyword_score', 0) + .5 * edge['similarity']
        elif method == 'ALCE_POSTHOC_INSPIRED':
            score = lambda edge: edge.get('tfidf_score', 0)
        else:
            score = lambda edge: edge.get('bertscore_score', 0)
        best = max(edges, key=lambda edge: (score(edge), -edge['doc']))
        candidates = [best['doc']] if score(best) > 0 else []
        reason = 'ungated_' + method.lower()
    elif method == 'LLM_SELECT_INSPIRED':
        raise ValueError('LLM selector requires explicit GPU-backed model inference in the pipeline')
    elif method == 'CECR':
        candidates = minimal_set(contrastive_edges(edges, cfg), atom_count, cfg)
        reason = 'hard_negative_margin'
    elif method == 'MEGCR':
        candidates = minimal_set(edges, atom_count, cfg)
        reason = 'minimum_evidence_cover'
    elif existing_valid:
        if method != 'SCCR_LITE' and cfg['ablation'] != 'no_graph':
            candidates = minimal_set([e for e in edges if e['doc'] in claim.citations], atom_count, cfg)
        else:
            candidates = claim.citations
        reason = 'remove_redundant_citations' if set(candidates) < set(claim.citations) else 'preserve_valid_citations'
    elif method in ('SCCR', 'SCCR_LITE', 'SCCR_FULL') and status == 'conflicting':
        reason = 'defer_conflicting_evidence'
    else:
        filtered = edges if cfg['ablation'] in ('no_contrastive', 'no_nli') else contrastive_edges(edges, cfg)
        if cfg['ablation'] != 'no_semantic':
            filtered = [e for e in filtered if e['similarity'] >= cfg['semantic_threshold']]
        if method == 'SCCR_LITE' or cfg['ablation'] == 'no_graph':
            chosen = []
            for atom in range(atom_count):
                eligible = [e for e in filtered if e['atom'] == atom and edge_sufficient(e, cfg)]
                if eligible:
                    chosen.append(max(eligible, key=lambda e: e['entailment'])['doc'])
            candidates = sorted(set(chosen)) if len(chosen) == atom_count else []
            if len(candidates) > cfg['max_citations']:
                candidates = []
        else:
            candidates = minimal_set(filtered, atom_count, cfg)
        if candidates:
            confidence = min(max((e['similarity'] * (1 - e.get('factual_mismatch', 0))
                                  if cfg['ablation'] == 'no_nli' else e['entailment'] * (1 - e['contradiction']))
                                 for e in filtered if e['atom'] == a and e['doc'] in candidates)
                             for a in range(atom_count))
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
    output = candidates if candidates else original_known
    if len(original_known) != len(claim.citations) and not candidates:
        reason = 'reject_invalid_reference'
    if output == claim.citations:
        action = ('FLAG_CONTRADICTED_CLAIM' if status == 'contradicted' else
                  'FLAG_UNSUPPORTED_CLAIM' if status == 'insufficient' else
                  'DEFER_UNCERTAIN_REPAIR' if reason.startswith('defer') or reason == 'selective_abstention' else
                  'KEEP_CITATION')
    elif any(i not in known_ids for i in claim.citations) and not candidates:
        action = 'REJECT_INVALID_CITATION'
    elif not claim.citations:
        action = 'ADD_CITATION'
    elif set(output) < set(claim.citations):
        action = 'REMOVE_REDUNDANT_CITATION'
    else:
        action = 'REPLACE_CITATION'
    return {'citations': output, 'changed': output != claim.citations, 'unsupported': not supported,
            'contradicted': status == 'contradicted', 'evidence_status': status,
            'existing_valid': existing_valid, 'reason': reason, 'action': action,
            'confidence': confidence, 'calibrated': calibrated}
