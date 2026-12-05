"""Citation edits preserve all non-citation characters, including whitespace."""
import re
from dataclasses import dataclass, asdict

CITATION = re.compile(r'\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]')


def strip_citations(text):
    return CITATION.sub('', text)


def citation_ids(text):
    return sorted({int(n) for match in CITATION.finditer(text) for n in re.findall(r'\d+', match.group())})


def atom_issue(source, atoms):
    """Return the conservative reason a decomposition cannot be trusted."""
    valid = isinstance(atoms, list) and 1 <= len(atoms) <= 5 and all(
        isinstance(atom, str) and len(atom.split()) >= 3 for atom in atoms
    )
    if not valid:
        return 'invalid_atom_structure'
    source_numbers = set(re.findall(r'\b\d+(?:[.,]\d+)*\b', source))
    atom_numbers = set(re.findall(r'\b\d+(?:[.,]\d+)*\b', ' '.join(atoms)))
    if source_numbers != atom_numbers:
        return 'numeric_detail_mismatch'
    source_entities = {w.lower() for w in re.findall(r'\b[A-Z][a-z]{1,}\b', source)}
    atom_entities = {w.lower() for w in re.findall(r'\b[A-Z][a-z]{1,}\b', ' '.join(atoms))}
    if not atom_entities <= source_entities:
        return 'new_named_entity'
    source_negative = bool(re.search(r'\b(?:no|not|never|neither|without)\b', source, re.I))
    atom_negative = bool(re.search(r'\b(?:no|not|never|neither|without)\b', ' '.join(atoms), re.I))
    if source_negative != atom_negative:
        return 'polarity_mismatch'
    # A strict lexical guard avoids inventing a new relation or qualifier.
    # Paraphrases that cannot pass retain the original sentence.
    function_words = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'in', 'on', 'at',
                      'to', 'of', 'and', 'or', 'with', 'for', 'by', 'it', 'this', 'that',
                      'has', 'have', 'had', 'as', 'from', 'be', 'been', 'being'}
    words = lambda text: set(re.findall(r"\b[^\W\d_]+\b", text.lower())) - function_words
    if not words(' '.join(atoms)) <= words(source):
        return 'new_content_word'
    return None


def safe_atoms(source, atoms):
    """Return validated atoms or the original sentence."""
    return (atoms, False) if atom_issue(source, atoms) is None else ([source], True)


@dataclass
class Claim:
    id: int
    start: int
    end: int
    source: str
    text: str
    citations: list
    atoms: list


def segment(answer):
    # Boundary after terminal punctuation and optional following citation blocks.
    boundary = re.compile(r'[.!?](?:[ \t]*\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\])*[ \t]*(?=\s|$)|\n+')
    spans = []
    start = 0
    for match in boundary.finditer(answer):
        end = match.end()
        if strip_citations(answer[start:end]).strip():
            spans.append((start, end))
        start = end
    if strip_citations(answer[start:]).strip():
        spans.append((start, len(answer)))
    claims = []
    for i, (start, end) in enumerate(spans):
        source = answer[start:end]
        text = strip_citations(source).strip()
        claims.append(Claim(i, start, end, source, text, citation_ids(source), [text]))
    return claims


def render(answer, claims, decisions, critic=False, action='flag'):
    edits = []
    for claim, decision in zip(claims, decisions, strict=True):
        if critic and decision['unsupported'] and action == 'remove':
            edits.append((claim.start, claim.end, ''))
            continue
        if decision['citations'] == claim.citations:
            continue
        raw = claim.source
        matches = list(CITATION.finditer(raw))
        replacement = ''.join(f'[{i}]' for i in decision['citations'])
        if matches:
            first = matches[0].start()
            # Delete only citation tokens, inserting at the first original citation.
            cleaned = strip_citations(raw)
            result = cleaned[:first] + replacement + cleaned[first:]
        else:
            pos = len(raw.rstrip())
            result = raw[:pos] + replacement + raw[pos:]
        edits.append((claim.start, claim.end, result))
    result = answer
    for start, end, text in reversed(edits):
        result = result[:start] + text + result[end:]
    if not (critic and action == 'remove') and strip_citations(result) != strip_citations(answer):
        raise AssertionError('Claim text preservation violated')
    return result
