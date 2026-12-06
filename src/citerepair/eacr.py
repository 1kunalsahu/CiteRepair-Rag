"""Experimental EACR evidence-state and tightly bounded edit logic.

Low NLI entailment or a local LLM verdict alone never authorizes an edit.
The manual research variants remain empirically unvalidated until public-label
and development evaluation is performed by the researcher.
"""
import re
from .critic import lexical_support_anchor
from .repair import edge_sufficient
from .factual import nli_premise, assess, NUMBER
import json

STATES = frozenset({
    'SUPPORTED_CORRECT_CITATION', 'SUPPORTED_WRONG_CITATION', 'CONTRADICTED',
    'INSUFFICIENT_EVIDENCE', 'UNCERTAIN', 'NON_FACTUAL_OR_ABSTENTION',
})


def classify_claim(claim, decision, edges, docs, cfg):
    """Classify a claim from original-pool signals without evaluator leakage."""
    if re.match(r'(?i)^(?:there is (?:not enough|insufficient) evidence|(?:it is|it remains) unclear whether|i (?:cannot|can.t) determine)\b', claim.text.strip()):
        return {'state': 'NON_FACTUAL_OR_ABSTENTION', 'supporting_docs': [],
                'conflicting_docs': [], 'reason': 'explicit_evidence_abstention'}
    if not claim.atoms or all(not atom.strip() for atom in claim.atoms):
        return {'state': 'NON_FACTUAL_OR_ABSTENTION', 'supporting_docs': [],
                'conflicting_docs': [], 'reason': 'no_factual_atom'}
    if re.match(r'(?i)^(?:he|she|they|it|this|that)\b', claim.text.strip()):
        return {'state': 'UNCERTAIN', 'supporting_docs': [],
                'conflicting_docs': [], 'reason': 'unresolved_coreference_requires_context'}
    by_id = {doc['id']: doc for doc in docs}
    support = []
    for atom_index in range(len(claim.atoms)):
        supporting = [edge['doc'] for edge in edges if edge['atom'] == atom_index
                      and edge_sufficient(edge, cfg)
                      and not edge.get('factual', {}).get('conflicts')]
        if not supporting:
            support = []
            break
        support.append(supporting)
    if support:
        supporting_docs = sorted(set().union(*map(set, support)))
        # State describes the *original* attribution. A successful repair must
        # not erase evidence that the initial citation was wrong.
        cited = set(claim.citations)
        correct = bool(cited) and all(cited & set(atom_docs) for atom_docs in support)
        return {'state': 'SUPPORTED_CORRECT_CITATION' if correct else 'SUPPORTED_WRONG_CITATION',
                'supporting_docs': supporting_docs, 'conflicting_docs': [],
                'reason': 'all_atomic_claims_have_verified_evidence'}
    anchors = [doc['id'] for doc in docs if lexical_support_anchor(claim, doc)]
    conflicts = [edge['doc'] for edge in edges if edge['doc'] in by_id
                 and edge['contradiction'] >= cfg['contradiction_detection_threshold']
                 and edge.get('factual', {}).get('conflicts')
                 and edge.get('factual', {}).get('shared_entities')]
    distinct = {str(by_id[doc].get('source_id') or doc) for doc in conflicts}
    if anchors:
        state, reason = 'UNCERTAIN', 'direct_text_anchor_vetoes_negative_decision'
    elif len(distinct) >= 2:
        state, reason = 'CONTRADICTED', 'two_independent_explicit_conflicts'
    elif conflicts:
        state, reason = 'UNCERTAIN', 'single_source_explicit_conflict'
    else:
        state, reason = 'INSUFFICIENT_EVIDENCE', 'no_verified_support_in_permitted_pool'
    return {'state': state, 'supporting_docs': [], 'conflicting_docs': sorted(set(conflicts)),
            'lexical_anchor_docs': anchors, 'reason': reason}


def validate_local_critic(value, docs):
    """Reject citations or evidence quotes invented by a local LLM."""
    if not isinstance(value, dict) or value.get('state') not in STATES:
        raise ValueError('Invalid local critic state')
    if not isinstance(value.get('evidence'), list):
        raise ValueError('Local critic must return evidence spans')
    by_id = {doc['id']: doc for doc in docs}
    for item in value['evidence']:
        if not isinstance(item, dict) or type(item.get('doc')) is not int or item['doc'] not in by_id:
            raise ValueError('Local critic cited an unknown document')
        quote = item.get('quote')
        if not isinstance(quote, str) or len(quote.strip()) < 8 or quote not in by_id[item['doc']]['text']:
            raise ValueError('Local critic evidence quote not found verbatim')
    if value['state'] in ('SUPPORTED_CORRECT_CITATION', 'SUPPORTED_WRONG_CITATION', 'CONTRADICTED') and not value['evidence']:
        raise ValueError('Positive or contradictory verdict requires a quoted span')
    return value


LOCAL_SCHEMA = {
    'type': 'object',
    'properties': {
        'state': {'type': 'string', 'enum': sorted(STATES)},
        'evidence': {'type': 'array', 'items': {'type': 'object',
                     'properties': {'doc': {'type': 'integer'}, 'quote': {'type': 'string'}},
                     'required': ['doc', 'quote'], 'additionalProperties': False}},
    },
    'required': ['state', 'evidence'], 'additionalProperties': False,
}


def local_critic(claim, docs, llm):
    """Ask local Qwen for quote-grounded diagnostics; never use it as truth.

    Complete selected sentence windows and their offsets are recorded. An
    invalid JSON/quote raises rather than entering a successful result cache.
    """
    spans = [{'doc': doc['id'], 'selection': nli_premise(claim.text, doc)} for doc in docs]
    evidence = '\n'.join(f"[{entry['doc']}] {entry['selection']['premise']}" for entry in spans)
    prompt = ('Classify this claim against only the numbered evidence. Return JSON with state and '
              'evidence entries containing a document number and a verbatim quote from that document. '
              'A neutral or uncertain NLI score is not proof of falsehood. Do not call unrelated '
              'passages contradictions. If no exact supporting or contradicting span exists, return '
              'an empty evidence array and UNCERTAIN or INSUFFICIENT_EVIDENCE. Do not rewrite the claim. '
              f'\nClaim: {claim.text}\nCurrent citations: {claim.citations}\nEvidence:\n{evidence}')
    raw = llm.chat(prompt, LOCAL_SCHEMA, purpose='eacr_local_critic')
    value = validate_local_critic(json.loads(raw), docs)
    return {'verdict': value, 'selected_spans': spans,
            'role': 'diagnostic_only_not_independent_evaluation'}


def recover_evidence(claim, edges, docs, cfg):
    """Rank claim-specific evidence in the *original permitted pool* only."""
    by_id = {doc['id']: doc for doc in docs}
    ranked = sorted((edge for edge in edges if edge['doc'] in by_id),
                    key=lambda edge: (bool(lexical_support_anchor(claim, by_id[edge['doc']])),
                                      edge['entailment'], -edge.get('factual_mismatch', 0)),
                    reverse=True)
    return [{'doc': edge['doc'], 'source_id': by_id[edge['doc']].get('source_id'),
             'entailment': edge['entailment'], 'contradiction': edge['contradiction'],
             'direct_anchor': lexical_support_anchor(claim, by_id[edge['doc']]),
             'selected_span': nli_premise(claim.text, by_id[edge['doc']])}
            for edge in ranked]


def quoted_conflict_docs(claim, state, local, docs):
    """Count only quotes that themselves express the anchored conflict."""
    by_id = {doc['id']: doc for doc in docs}
    allowed = set(state['conflicting_docs'])
    return {item['doc'] for item in local['verdict']['evidence']
            if item['doc'] in allowed and item['doc'] in by_id and
            assess(claim.text, item['quote'])['conflicts']}


def proposed_numeric_correction(claim, state, local, docs):
    """Return one corroborated single-token number correction or abstain.

    The quote-grounded local verdict is only a corroborating veto, never the
    factual source. Multiple candidate numbers, units, qualifiers or atomic
    propositions are deliberately outside this narrow correction protocol.
    """
    if state['state'] != 'CONTRADICTED' or len(claim.atoms) != 1:
        return None
    if local['verdict']['state'] != 'CONTRADICTED':
        return None
    old = list(NUMBER.finditer(claim.text))
    if len(old) != 1 or not re.search(r'\b(?:born|died|founded|established|released|published)\b', claim.text, re.I):
        return None
    by_id = {doc['id']: doc for doc in docs}
    quoted_ids = quoted_conflict_docs(claim, state, local, docs)
    candidates = []
    for doc_id in state['conflicting_docs']:
        if doc_id not in quoted_ids:
            continue
        doc = by_id[doc_id]
        span = nli_premise(claim.text, doc)['text']
        if not assess(claim.text, span)['conflicts']:
            continue
        numbers = set(NUMBER.findall(span)) - {old[0].group()}
        if len(numbers) == 1:
            candidates.append((str(doc.get('source_id') or doc_id), next(iter(numbers)), doc_id))
    if len({source for source, _, _ in candidates}) < 2 or len({value for _, value, _ in candidates}) != 1:
        return None
    replacement = candidates[0][1]
    proposed = claim.text[:old[0].start()] + replacement + claim.text[old[0].end():]
    return {'text': proposed, 'citations': sorted({doc_id for _, _, doc_id in candidates}),
            'old_number': old[0].group(), 'new_number': replacement,
            'reason': 'two_source_quoted_functional_numeric_correction'}
