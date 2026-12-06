"""Conservative, explainable factual-consistency cues for citation candidates.

Absence of a cue is not proof of contradiction. NLI and human labels remain
separate from these deterministic features.
"""
from __future__ import annotations

import re
import unicodedata
from .storage import digest

TOKEN = re.compile(r"[\w]+(?:[.,][0-9]+)?", re.UNICODE)
NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")
DATE = re.compile(r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4}|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+\d{4})\b", re.I)
QUANTITY = re.compile(r"\b(\d+(?:[.,]\d+)*)\s*(kg|kilograms?|g|grams?|km|kilometers?|miles?|meters?|cm|percent|%|million|billion|goals?|points?|years?|dollars?|usd|eur|hours?)\b", re.I)
NEGATION = re.compile(r"\b(?:not|never|no|without|neither|cannot|didn't|wasn't|isn't)\b", re.I)
RELATIONS = {
    'birth': {'born', 'birth'},
    'death': {'died', 'death'},
    'founding': {'founded', 'established', 'created'},
    'release': {'release', 'released', 'launch', 'launched', 'publish', 'published'},
    'location': {'located', 'situated', 'based'},
    'winning': {'won', 'winner', 'defeated'},
    'authorship': {'wrote', 'authored', 'written'},
    'scoring': {'scored', 'goals', 'points'},
}
QUALIFIERS = {'only', 'first', 'last', 'highest', 'lowest', 'most', 'least', 'all', 'none', 'exactly', 'approximately'}
STOP_ENTITIES = {'A', 'An', 'The', 'In', 'On', 'At', 'For', 'It', 'He', 'She', 'They', 'This', 'That', 'And', 'But'}


def fold(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(c))


def entity_mentions(text: str) -> list[str]:
    tokens = re.findall(r"\b(?:[A-Z][\w'-]*|[A-Z]{2,})(?:\s+(?:[A-Z][\w'-]*|(?:of|the|de|and)\b))*", text)
    return [fold(t) for t in tokens if t.split()[0] not in STOP_ENTITIES and len(t) > 1]


def entities(text: str) -> set[str]:
    return set(entity_mentions(text))


def relations(text: str) -> set[str]:
    words = set(fold(t) for t in TOKEN.findall(text))
    return {name for name, forms in RELATIONS.items() if words & forms}


def _parts(text: str) -> dict:
    return {
        'numbers': set(NUMBER.findall(text)),
        'dates': {fold(x) for x in DATE.findall(text)},
        'quantities': {(n, fold(u)) for n, u in QUANTITY.findall(text)},
        'entities': entities(text),
        'primary_entity': next(iter(entity_mentions(text)), None),
        'relations': relations(text),
        'negated': bool(NEGATION.search(text)),
        'qualifiers': set(fold(t) for t in TOKEN.findall(text)) & QUALIFIERS,
    }


def evidence_span(claim: str, passage: str, max_chars: int = 1100) -> dict:
    """Return the best contiguous sentence window and original character offsets."""
    chunks = [(m.start(), m.end(), m.group()) for m in re.finditer(r'[^.!?\n]+(?:[.!?]+|$)', passage) if m.group().strip()]
    if not chunks:
        return {'start': 0, 'end': min(len(passage), max_chars), 'text': passage[:max_chars]}
    claim_terms = {fold(t) for t in TOKEN.findall(claim) if len(t) > 2}
    anchor_numbers = set(NUMBER.findall(claim))
    windows = []
    for i in range(len(chunks)):
        for j in range(i, min(len(chunks), i + 3)):
            start, end = chunks[i][0], chunks[j][1]
            if end - start > max_chars:
                break
            text = passage[start:end]
            terms = {fold(t) for t in TOKEN.findall(text)}
            score = len(claim_terms & terms) + 3 * len(anchor_numbers & set(NUMBER.findall(text)))
            windows.append((score, -(end - start), start, end))
    if not windows:
        raise ValueError('No evidence span fits the configured window; reduce passage length explicitly')
    _, _, start, end = max(windows)
    return {'start': start, 'end': end, 'text': passage[start:end].strip()}


def nli_premise(claim: str, document: dict) -> dict:
    """Keep the passage title with its selected span for NLI.

    Retrieved ALCE snippets can say 'single tournament' while the title alone
    identifies which tournament. Offsets remain relative to the original text.
    """
    span = evidence_span(claim, document['text'])
    title = document.get('title', '').strip()
    prefix = title.rstrip('. ') + '. ' if title else ''
    return {**span, 'premise': prefix + span['text']}


def focused_nli_premise(claim: str, document: dict) -> dict:
    """Versioned diagnostic: shortest source window with near-maximal term cover.

    Selection never reads NLI probabilities or gold labels. The legacy premise
    and its benchmark scores remain unchanged.
    """
    passage = document['text']
    chunks = [(m.start(), m.end()) for m in re.finditer(r'[^.!?\n]+(?:[.!?]+|$)', passage)
              if m.group().strip()]
    if not chunks:
        return nli_premise(claim, document)
    stop = {'the', 'and', 'that', 'with', 'from', 'this', 'which', 'were', 'was',
            'are', 'for', 'his', 'her', 'its', 'have', 'has', 'had', 'into', 'after'}
    terms = {fold(t) for t in TOKEN.findall(claim) if len(t) > 2} - stop
    numbers = set(NUMBER.findall(claim))
    title = document.get('title', '').strip()
    title_terms = {fold(t) for t in TOKEN.findall(title)}
    title_numbers = set(NUMBER.findall(title))
    candidates = []
    for i in range(len(chunks)):
        for j in range(i, min(i + 3, len(chunks))):
            start, end = chunks[i][0], chunks[j][1]
            if end - start > 1100:
                break
            text = passage[start:end].strip()
            present = title_terms | {fold(t) for t in TOKEN.findall(text)}
            cover = len(terms & present) + 2 * len(numbers & (title_numbers | set(NUMBER.findall(text))))
            candidates.append((cover, end - start, start, end, text))
    best = max(candidate[0] for candidate in candidates)
    chosen = min((candidate for candidate in candidates if candidate[0] >= best - 1),
                 key=lambda candidate: (candidate[1], -candidate[0], candidate[2]))
    prefix = title.rstrip('. ') + '. ' if title else ''
    return {'start': chosen[2], 'end': chosen[3], 'text': chosen[4],
            'premise': prefix + chosen[4], 'coverage': chosen[0],
            'max_coverage': best, 'protocol': 'focused-span-v3'}


def joint_nli_premise(claim: str, documents: list[dict], tokenizer, max_tokens: int = 512) -> dict:
    """Choose complete, claim-relevant sentence windows from every cited source.

    No token truncation is allowed. Offsets and omitted claim terms are returned
    so a shortened premise cannot silently become proof of joint support.
    """
    if not documents:
        raise ValueError('Joint verification requires cited documents')
    terms = {fold(t) for t in TOKEN.findall(claim) if len(t) > 3}
    numbers = set(NUMBER.findall(claim))
    choices = []
    for doc in documents:
        passage = doc['text']
        chunks = [(m.start(), m.end()) for m in re.finditer(r'[^.!?\n]+(?:[.!?]+|$)', passage)
                  if m.group().strip()]
        if not chunks:
            chunks = [(0, len(passage))]
        candidates = []
        for i in range(len(chunks)):
            for j in range(i, min(i + 3, len(chunks))):
                start, end = chunks[i][0], chunks[j][1]
                snippet = passage[start:end].strip()
                title = doc.get('title', '').strip()
                text = (title.rstrip('. ') + '. ' if title else '') + snippet
                found = terms & {fold(t) for t in TOKEN.findall(text)}
                found_numbers = numbers & set(NUMBER.findall(text))
                candidates.append({'doc': doc['id'], 'start': start, 'end': end,
                                   'text': text, 'found': found, 'numbers': found_numbers,
                                   'source_digest': digest(passage)})
        # Retain the strongest short and long windows. The final choice scores
        # union coverage across sources, not isolated document overlap.
        candidates.sort(key=lambda c: (len(c['found']) + 3 * len(c['numbers']),
                                       -len(c['text']), -c['start']), reverse=True)
        choices.append(candidates[:16])
    # Bounded beam avoids an exponential product when an original answer cites
    # all five retrieved documents. Every retained candidate fits the model.
    beam = [([], set(), set(), 0)]
    for candidates in choices:
        expanded = []
        for prior, covered, covered_numbers, _ in beam:
            for candidate in candidates:
                combination = prior + [candidate]
                premise = '\n\n'.join(c['text'] for c in combination)
                count = len(tokenizer(premise, claim, truncation=False)['input_ids'])
                if count <= max_tokens:
                    expanded.append((combination, covered | candidate['found'],
                                     covered_numbers | candidate['numbers'], count))
        expanded.sort(key=lambda item: (len(item[2]), len(item[1]), -item[3]), reverse=True)
        beam = expanded[:32]
        if not beam:
            break
    if not beam:
        return {'available': False, 'reason': 'no_complete_sentence_window_fits',
                'max_tokens': max_tokens, 'source_digests': [digest(d['text']) for d in documents]}
    combination, covered, _, count = beam[0]
    premise = '\n\n'.join(c['text'] for c in combination)
    all_available = set().union(*(terms & {fold(t) for t in TOKEN.findall(
        d.get('title', '') + ' ' + d['text'])} for d in documents))
    omitted = sorted(all_available - covered)
    return {'available': True, 'premise': premise, 'tokens': count,
            'max_tokens': max_tokens, 'spans': [{k: c[k] for k in ('doc', 'start', 'end', 'source_digest')}
                                              for c in combination],
            'omitted_claim_terms': omitted, 'coverage_complete': not omitted}


def assess(claim: str, evidence: str) -> dict:
    """Return missing cues and explicit conflict warnings, never a truth label."""
    c, e = _parts(claim), _parts(evidence)
    missing = {}
    for key in ('numbers', 'dates', 'quantities', 'entities', 'relations', 'qualifiers'):
        absent = c[key] - e[key]
        if absent:
            missing[key] = sorted(map(str, absent))
    if c['negated'] != e['negated']:
        missing['negation'] = ['polarity differs']
    anchors_match = (c['primary_entity'] is not None and c['primary_entity'] == e['primary_entity']
                     and bool(c['relations'] & e['relations']))
    conflicts = []
    if anchors_match:
        if c['numbers'] and e['numbers'] and not c['numbers'] & e['numbers']:
            conflicts.append('same-entity-relation-different-number')
        if c['dates'] and e['dates'] and not c['dates'] & e['dates']:
            conflicts.append('same-entity-relation-different-date')
        if c['negated'] != e['negated']:
            conflicts.append('same-entity-relation-opposite-polarity')
    # Each category contributes at most one cue, preventing long numeric lists
    # from overwhelming NLI while retaining a transparent mismatch signal.
    mismatch = len(missing) / 7
    return {'mismatch': mismatch, 'missing': missing, 'conflicts': conflicts,
            'shared_entities': sorted(c['entities'] & e['entities']),
            'shared_relations': sorted(c['relations'] & e['relations'])}


def verified_perturbation(claim: str, evidence: str) -> str | None:
    """Create an incompatible alternate year only for a functional relation."""
    c, e = _parts(claim), _parts(evidence)
    shared = c['relations'] & e['relations']
    functional = bool(shared & {'birth', 'death', 'founding'}) or ('release' in shared and 'first' in c['qualifiers'])
    years = re.findall(r'\b(?:1[0-9]{3}|20[0-9]{2})\b', claim)
    if not (functional and c['primary_entity'] and c['primary_entity'] == e['primary_entity']
            and len(years) == 1 and years[0] in evidence):
        return None
    alternative = str(int(years[0]) + 1)
    if alternative in evidence:
        return None
    return re.sub(r'\b' + re.escape(years[0]) + r'\b', alternative, claim, count=1)
