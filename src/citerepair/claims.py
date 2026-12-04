"""Citation edits preserve all non-citation characters, including whitespace."""
import re
from dataclasses import dataclass, asdict

CITATION = re.compile(r'\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]')


def strip_citations(text):
    return CITATION.sub('', text)


def citation_ids(text):
    return sorted({int(n) for match in CITATION.finditer(text) for n in re.findall(r'\d+', match.group())})


def safe_atoms(source, atoms):
    """Reject malformed decomposition or loss of explicit numeric facts."""
    valid = isinstance(atoms, list) and 1 <= len(atoms) <= 5 and all(
        isinstance(atom, str) and len(atom.split()) >= 3 for atom in atoms
    )
    if valid:
        source_numbers = set(re.findall(r'\b\d+(?:[.,]\d+)*\b', source))
        atom_numbers = set(re.findall(r'\b\d+(?:[.,]\d+)*\b', ' '.join(atoms)))
        valid = source_numbers <= atom_numbers
    return (atoms, False) if valid else ([source], True)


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
