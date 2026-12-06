"""Sentence-scoped citations and claim-preserving citation edits."""
import re
from dataclasses import dataclass, asdict

CITATION = re.compile(r'\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]')
_TOKEN = r'\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]'
# A conjunction between two citation tokens is citation syntax, not claim text.
CITATION_RUN = re.compile(_TOKEN + r'(?:[ \t]*(?:(?:[,;][ \t]*(?:and[ \t]+)?)|(?:and|&)[ \t]*)?' + _TOKEN + r')+', re.I)


def strip_citations(text):
    return CITATION.sub('', CITATION_RUN.sub('', text))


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
    if not words(source) <= words(' '.join(atoms)):
        return 'omitted_content_word'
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
    # A citation followed by lower-case prose starts the next sentence: ". [3] states".
    # Citation blocks followed by a new sentence or end stay with the prior sentence.
    spans = []
    start = 0
    for match in re.finditer(r'[.!?]|\n+', answer):
        end = match.end()
        if match.group() == '.':
            around = answer[max(0, match.start() - 4):min(len(answer), end + 4)]
            # Initials and common dotted abbreviations are not sentence ends.
            if (re.search(r'\b[A-Za-z]\.\s*[A-Za-z]\b', around) and
                    re.match(r'\s*[A-Za-z]\b', answer[end:])) or re.search(
                        r'(?:\b[A-Za-z]\.){2,}$', answer[:end]):
                continue
        if not match.group().startswith('\n') and not (end == len(answer) or answer[end].isspace()):
            continue
        if not match.group().startswith('\n'):
            cursor = end
            while cursor < len(answer) and answer[cursor] in ' \t':
                cursor += 1
            first_cite = CITATION.match(answer, cursor)
            if first_cite:
                citation_end = first_cite.end()
                while True:
                    next_cite = re.match(r'[ \t]*' + _TOKEN, answer[citation_end:])
                    if not next_cite:
                        break
                    citation_end += next_cite.end()
                after = answer[citation_end:]
                if not re.match(r'[ \t]+[a-z]', after):
                    end = citation_end
            while end < len(answer) and answer[end] in ' \t':
                end += 1
        if end <= start:
            continue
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
        if critic and decision.get('remove_claim', False) and action == 'remove':
            edits.append((claim.start, claim.end, ''))
            continue
        if decision['citations'] == claim.citations and not decision.get('replacement_claim'):
            continue
        raw = claim.source
        matches = list(CITATION.finditer(raw))
        replacement = ''.join(f'[{i}]' for i in decision['citations'])
        if matches:
            run = next((m for m in CITATION_RUN.finditer(raw) if m.start() == matches[0].start()), None)
            if run and run.end() == matches[-1].end():
                result = raw[:run.start()] + replacement + raw[run.end():]
            else:
                first = matches[0].start()
                cleaned = strip_citations(raw)
                result = cleaned[:first] + replacement + cleaned[first:]
        else:
            pos = len(raw.rstrip())
            # A new citation after a sentence-ending period can join a citation
            # leading the next sentence into one CITATION_RUN across the space.
            # Put it before the punctuation, leaving every non-citation byte intact.
            terminal = re.search(r'[.!?]["\'\)\]]*$', raw[:pos])
            if terminal:
                pos = terminal.start()
            result = raw[:pos] + replacement + raw[pos:]
        if decision.get('replacement_claim'):
            if raw.count(claim.text) != 1 or result.count(claim.text) != 1:
                raise AssertionError('Correction cannot be anchored to exactly one original claim')
            result = result.replace(claim.text, decision['replacement_claim'], 1)
            expected = strip_citations(raw).replace(claim.text, decision['replacement_claim'], 1)
            if strip_citations(result) != expected:
                raise AssertionError('Correction changed text outside the targeted claim')
        elif strip_citations(result) != strip_citations(raw):
            raise AssertionError('Claim text preservation violated')
        edits.append((claim.start, claim.end, result))
    result = answer
    for start, end, text in reversed(edits):
        result = result[:start] + text + result[end:]
    expected = answer
    for claim, decision in reversed(list(zip(claims, decisions, strict=True))):
        if critic and action == 'remove' and decision.get('remove_claim', False):
            expected = expected[:claim.start] + expected[claim.end:]
        elif decision.get('replacement_claim'):
            if claim.source.count(claim.text) != 1:
                raise AssertionError('Correction cannot be anchored to exactly one original claim')
            corrected = claim.source.replace(claim.text, decision['replacement_claim'], 1)
            expected = expected[:claim.start] + corrected + expected[claim.end:]
    if strip_citations(result) != strip_citations(expected):
        raise AssertionError('Claim text preservation violated')
    return result
