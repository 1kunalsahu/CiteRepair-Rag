"""Opt-in development-calibrated critic over the fixed retrieval pool.

This is an experimental support-in-pool decision, not a truth oracle.
Independent evaluation probabilities are never used here.
"""
from .critic import lexical_support_anchor
from .factual import joint_nli_premise
from .models import nli_tokenizer
from .storage import ROOT, read_json, write_json, file_digest, digest


def apply_experimental(claims, decisions, features, docs, hf, cfg):
    calibration_path = cfg.get('critic_calibration')
    calibration = read_json(calibration_path) if calibration_path else None
    if cfg['critic_action'] == 'remove' and not calibration:
        raise ValueError('Experimental critic removal requires human-adjudicated development calibration')
    if calibration and (not calibration.get('human_adjudicated') or calibration.get('version') != 1):
        raise ValueError('Invalid experimental critic calibration')
    tokenizer = nli_tokenizer(cfg['nli_model'])
    recoveries = [[] for _ in claims]
    pending = []
    for index, (claim, decision) in enumerate(zip(claims, decisions, strict=True)):
        initial_support = decision['evidence_status'] in ('supported', 'conflicting')
        anchors = [d['id'] for d in docs if lexical_support_anchor(claim, d)]
        if not initial_support and not anchors:
            for atom in claim.atoms:
                for doc in docs:
                    selection = joint_nli_premise(atom, [doc], tokenizer)
                    record = {'atom': atom, 'doc': doc['id'], 'selection': selection}
                    recoveries[index].append(record)
                    if selection['available'] and selection['coverage_complete']:
                        pending.append((record, selection['premise'], atom))
    if pending:
        probabilities = hf.classify([(premise, atom) for _, premise, atom in pending], cfg['nli_model'])
        for (record, _, _), probability in zip(pending, probabilities, strict=True):
            record['probabilities'] = probability
    checks = []
    for claim, decision, edges, recovered in zip(claims, decisions, features, recoveries, strict=True):
        initial_support = decision['evidence_status'] in ('supported', 'conflicting')
        anchors = [d['id'] for d in docs if lexical_support_anchor(claim, d)]
        complete = bool(recovered) and all(r['selection']['available'] and
                                           r['selection']['coverage_complete'] for r in recovered)
        all_edges = list(edges) + [r['probabilities'] for r in recovered if 'probabilities' in r]
        max_entailment = max((e['entailment'] for e in all_edges), default=1.0)
        # An unrelated passage can receive a large NLI contradiction score.
        # Only explicit factual conflicts for the same claim can support a
        # contradiction diagnosis; otherwise this is uncertainty/absence.
        explicit_conflicts = [e for e in edges if e.get('factual', {}).get('conflicts')
                              and e.get('factual', {}).get('shared_entities')]
        max_contradiction = max((e['contradiction'] for e in explicit_conflicts), default=0.0)
        has_support = initial_support or all(any(
            r['atom'] == atom and r.get('probabilities', {}).get('entailment', 0) >= cfg['entailment_threshold'] and
            r.get('probabilities', {}).get('contradiction', 1) <= cfg['contradiction_threshold']
            for r in recovered) for atom in claim.atoms)
        risk = 1 - max_entailment
        if has_support:
            category = 'supported_after_recovery' if recovered else 'supported'
        elif anchors or not complete:
            category = 'uncertain'
        elif max_contradiction >= cfg['contradiction_detection_threshold']:
            category = 'contradictory_evidence'
        else:
            category = 'insufficient_evidence_in_pool'
        eligible = (category in ('contradictory_evidence', 'insufficient_evidence_in_pool')
                    and calibration is not None and risk >= calibration['risk_threshold'])
        checks.append({'category': category, 'risk': risk, 'max_entailment': max_entailment,
                       'max_contradiction': max_contradiction, 'recovery_complete': complete,
                       'recovered': recovered, 'lexical_anchor_docs': anchors,
                       'remove_candidate': eligible,
                       'calibration_digest': file_digest(calibration_path) if calibration else None})
    candidates = [i for i, c in enumerate(checks) if c['remove_candidate']]
    supported_count = sum(c['category'].startswith('supported') for c in checks)
    allow = len(candidates) == 1 and supported_count >= 1 and len(claims) > 1
    for i, (decision, check) in enumerate(zip(decisions, checks, strict=True)):
        check['remove_claim'] = bool(allow and i in candidates)
        check['reason'] = ('calibrated_development_removal' if check['remove_claim'] else
                           'preserve_for_support_uncertainty_or_completeness')
        decision['critic'] = check
        decision['remove_claim'] = check['remove_claim']
    return decisions


def calibrate_from_development(run_id, labels_path, output, root=ROOT):
    """Fit a zero-observed-false-removal threshold on human-adjudicated dev labels."""
    directory = root / 'results' / run_id
    manifest = read_json(directory / 'manifest.json')
    state = read_json(directory / 'checkpoint.json')
    if state['status'] != 'complete' or 'SCCR_CRITIC_EXPERIMENTAL' not in manifest['methods']:
        raise ValueError('Calibration requires a completed experimental-critic development run')
    labels = read_json(labels_path)
    if (labels.get('human_adjudicated') is not True or labels.get('source_run_id') != run_id or
            not isinstance(labels.get('examples'), list)):
        raise ValueError('Human-adjudicated examples are required')
    by_key = {}
    for item in labels['examples']:
        key = (str(item['question_id']), int(item['claim_id']))
        if key in by_key or type(item.get('safe_to_remove')) is not bool:
            raise ValueError('Duplicate or invalid human label')
        by_key[key] = item['safe_to_remove']
    scores = []
    expected_keys = set()
    from .storage import file_digest
    for question_id, expected_hash in state['completed'].items():
        path = directory / 'questions' / (digest(question_id)[:20] + '.json')
        if file_digest(path) != expected_hash:
            raise ValueError('Development checkpoint hash mismatch')
        row = read_json(path)
        for claim, decision in zip(row['initial']['claims'], row['outputs']['SCCR_CRITIC_EXPERIMENTAL']['decisions'], strict=True):
            key = (question_id, claim['id'])
            if key in by_key:
                check = decision['critic']
                if check['category'] in ('contradictory_evidence', 'insufficient_evidence_in_pool'):
                    scores.append((check['risk'], by_key[key]))
            if decision['critic']['category'] in ('contradictory_evidence', 'insufficient_evidence_in_pool'):
                expected_keys.add(key)
    if set(by_key) != expected_keys:
        raise ValueError('All and only eligible development claims require human labels')
    if not scores or not any(label for _, label in scores) or not any(not label for _, label in scores):
        raise ValueError('Calibration requires both positive and negative adjudicated candidates')
    thresholds = sorted({risk for risk, _ in scores}, reverse=True)
    safe = [t for t in thresholds if not any(r >= t and not label for r, label in scores)]
    threshold = min(safe) if safe else 1.01
    result = {'version': 1, 'human_adjudicated': True, 'risk_threshold': threshold,
              'development_run_id': run_id, 'development_question_ids': manifest['question_ids'],
              'development_checkpoint_digest': file_digest(directory / 'checkpoint.json'),
              'labels_digest': file_digest(labels_path), 'candidate_labels': len(scores),
              'observed_false_removals_at_threshold': 0,
              'note': 'Dev-set zero observed false removals is not a population guarantee.'}
    write_json(output, result)
    return result


def export_development_labels(run_id, output, root=ROOT):
    """Create a human-adjudication template without independent evaluator labels."""
    directory = root / 'results' / run_id
    manifest = read_json(directory / 'manifest.json')
    state = read_json(directory / 'checkpoint.json')
    if state['status'] != 'complete' or 'SCCR_CRITIC_EXPERIMENTAL' not in manifest['methods']:
        raise ValueError('A complete experimental-critic development run is required')
    examples = []
    for question_id, expected_hash in state['completed'].items():
        path = directory / 'questions' / (digest(question_id)[:20] + '.json')
        if file_digest(path) != expected_hash:
            raise ValueError('Development checkpoint hash mismatch')
        row = read_json(path)
        for claim, decision in zip(row['initial']['claims'], row['outputs']['SCCR_CRITIC_EXPERIMENTAL']['decisions'], strict=True):
            check = decision['critic']
            if check['category'] not in ('contradictory_evidence', 'insufficient_evidence_in_pool'):
                continue
            examples.append({'question_id': question_id, 'claim_id': claim['id'],
                             'question': row['question'], 'claim': claim['text'],
                             'permitted_evidence': [{'id': d['id'], 'title': d.get('title', ''), 'text': d['text']}
                                                    for d in row['docs']],
                             'verifier_category': check['category'], 'verifier_risk': check['risk'],
                             'safe_to_remove': None})
    result = {'human_adjudicated': False, 'source_run_id': run_id,
              'instruction': 'Two independent reviewers adjudicate claim truth, evidence sufficiency, and answer completeness; resolve disagreements. Set safe_to_remove to true or false and human_adjudicated to true only after adjudication.',
              'examples': examples}
    write_json(output, result)
    return {'examples': len(examples), 'output': str(output)}
