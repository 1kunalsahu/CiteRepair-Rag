"""Validate LLM decomposition against deterministic sentence IDs."""
import json
import re
from .claims import atom_issue


class ExtractionError(ValueError):
    pass


def normalize_id(value):
    if type(value) is int and value >= 0:
        return value, None
    if isinstance(value, str) and re.fullmatch(r'\d+', value.strip()):
        return int(value.strip()), 'string_id_normalized'
    raise ExtractionError(f'invalid_parent_id:{value!r}')


def validate_extraction(payload, claims):
    """Return one atom list per program-owned parent; never invent a parent."""
    if not isinstance(payload, dict) or set(payload) != {'claims'} or not isinstance(payload['claims'], list):
        raise ExtractionError('invalid_extraction_structure')
    expected = {claim.id for claim in claims}
    if len(expected) != len(claims):
        raise ExtractionError('duplicate_program_claim_ids')
    grouped = {claim.id: [] for claim in claims}
    warnings = []
    if not payload['claims']:
        raise ExtractionError('empty_extraction')
    seen = set()
    for item in payload['claims']:
        if not isinstance(item, dict) or set(item) != {'id', 'atoms'}:
            raise ExtractionError('invalid_claim_entry')
        parent, note = normalize_id(item['id'])
        if parent not in expected:
            raise ExtractionError(f'unknown_parent_id:{parent}')
        if note:
            warnings.append({'claim_id': parent, 'reason': note})
        atoms = item['atoms']
        if not isinstance(atoms, list) or not atoms or any(not isinstance(a, str) or not a.strip() for a in atoms):
            raise ExtractionError(f'invalid_atoms_for_parent:{parent}')
        if parent in seen:
            warnings.append({'claim_id': parent, 'reason': 'duplicate_parent_entries_merged'})
        seen.add(parent)
        for atom in atoms:
            cleaned = atom.strip()
            if cleaned in grouped[parent]:
                warnings.append({'claim_id': parent, 'reason': 'duplicate_atom_removed'})
            else:
                grouped[parent].append(cleaned)
        if len(grouped[parent]) > 5:
            raise ExtractionError(f'too_many_atoms_for_parent:{parent}')
    missing = expected - seen
    if missing:
        raise ExtractionError(f'missing_parent_ids:{sorted(missing)}')
    for claim in claims:
        issue = atom_issue(claim.text, grouped[claim.id])
        if issue:
            grouped[claim.id] = [claim.text]
            warnings.append({'claim_id': claim.id,
                             'reason': issue + '_sentence_fallback'})
    return grouped, warnings


def extract(llm, prompt, schema, claims):
    """Two structured attempts; then explicit sentence-level fallback for all parents."""
    failures = []
    for attempt in (1, 2):
        request = prompt if attempt == 1 else (prompt + '\nCorrection: Return one object per parent id. '
            'If a sentence has multiple facts, put all its atoms in the SAME atoms array. '
            'Include every input id exactly once; do not add IDs.')
        try:
            payload = json.loads(llm.chat(request, schema, purpose='atomic_extraction'))
            mapping, warnings = validate_extraction(payload, claims)
            return mapping, warnings, {'attempts': attempt, 'failures': failures, 'fallback': False}
        except (json.JSONDecodeError, ExtractionError, RuntimeError, KeyError, TypeError) as exc:
            failures.append({'attempt': attempt, 'reason': f'{type(exc).__name__}:{exc}'})
    return ({claim.id: [claim.text] for claim in claims},
            [{'claim_id': claim.id, 'reason': 'extraction_retry_exhausted_sentence_fallback'} for claim in claims],
            {'attempts': 2, 'failures': failures, 'fallback': True})
