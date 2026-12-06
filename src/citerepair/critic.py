"""Conservative repair-verifier-only removal gate; evaluation NLI is never an input."""
import re
from .factual import NUMBER, fold

_STOP = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'has', 'have', 'had', 'in',
         'on', 'at', 'to', 'of', 'and', 'or', 'by', 'with', 'as', 'from', 'this',
         'that', 'according', 'evidence', 'states', 'confirms', 'sources'}


def _words(value):
    return {word for word in re.findall(r'\w+', fold(value)) if len(word) > 2 and word not in _STOP}


def lexical_support_anchor(claim, document):
    """A matching numeric fact or long literal phrase is a veto, never proof of truth."""
    source = fold(document['text'])
    numbers = set(NUMBER.findall(claim.text))
    if numbers and numbers <= set(NUMBER.findall(source)) and len(_words(claim.text) & _words(source)) >= 3:
        return True
    words = [w for w in re.findall(r'\w+', fold(claim.text)) if w not in _STOP]
    # Compare content-token sequences on both sides. Previously the source kept
    # stopwords while the claim dropped them, missing near-verbatim support.
    source_words = [w for w in re.findall(r'\w+', source) if w not in _STOP]
    source_phrase = ' '.join(source_words)
    return any(' '.join(words[i:i + 5]) in source_phrase
               for i in range(max(0, len(words) - 4)))


def verdict(claim, decision, edges, docs, cfg):
    """Classify evidence and mark only corroborated explicit contradiction eligible."""
    status = decision['evidence_status']
    anchors = [doc['id'] for doc in docs if lexical_support_anchor(claim, doc)]
    conflicts = sorted({(str(doc.get('source_id') or doc['id']), doc['id'])
                        for doc in docs for edge in edges
                        if edge['doc'] == doc['id'] and edge.get('factual', {}).get('conflicts')
                        and edge['contradiction'] >= cfg['contradiction_detection_threshold']})
    distinct_sources = {source for source, _ in conflicts}
    if status == 'supported':
        category = 'supported'
    elif status == 'conflicting' or anchors:
        category = 'uncertain'
    elif status == 'contradicted':
        category = ('confirmed_lack_of_support' if len(claim.atoms) == 1 and len(distinct_sources) >= 2
                    else 'contradictory_evidence')
    else:
        category = 'insufficient_evidence'
    return {'category': category, 'remove_candidate': category == 'confirmed_lack_of_support',
            'lexical_anchor_docs': anchors, 'explicit_conflict_docs': [doc for _, doc in conflicts],
            'reason': 'two_independent_explicit_conflicts' if category == 'confirmed_lack_of_support'
            else 'preserve_without_corroborated_contradiction'}


def apply_safeguards(claims, decisions, features, docs, cfg):
    """Retain a supported answer claim and avoid deleting every claim."""
    checks = [verdict(claim, decision, edges, docs, cfg)
              for claim, decision, edges in zip(claims, decisions, features, strict=True)]
    supported_count = sum(check['category'] == 'supported' for check in checks)
    candidates = [i for i, check in enumerate(checks) if check['remove_candidate']]
    # Multiple simultaneous deletions need human adjudication before an automatic edit.
    allow = len(candidates) == 1 and supported_count >= 1 and len(claims) > 1
    for i, (decision, check) in enumerate(zip(decisions, checks, strict=True)):
        check['remove_claim'] = bool(allow and i in candidates)
        if check['remove_candidate'] and not check['remove_claim']:
            check['reason'] = 'answer_completeness_or_multiple_removals_requires_review'
        decision['critic'] = check
        decision['remove_claim'] = check['remove_claim']
    return decisions
