"""Synthetic regressions for citation ownership and factual qualifiers."""
from citerepair.claims import atom_issue, render, segment, strip_citations
from citerepair.primary_reporting import aggregate


def test_sentence_leading_citations_attach_forward():
    answer = 'Charlie Day plays Charlie [1]. [3] states Charlie Day played him. [4] confirms the role.'
    claims = segment(answer)
    assert [claim.citations for claim in claims] == [[1], [3], [4]]
    assert [claim.text for claim in claims] == [
        'Charlie Day plays Charlie .', 'states Charlie Day played him.', 'confirms the role.']


def test_trailing_and_consecutive_citations_attach_backward():
    claims = segment('One fact. [1] [2] Another fact [3][4]. Final fact. [5]')
    assert [claim.citations for claim in claims] == [[1, 2], [3, 4], [5]]


def test_conjunction_is_citation_syntax_and_renders_grammatically():
    answer = 'Virginia has 34 state parks according to evidence [1] and [2].'
    claim = segment(answer)[0]
    repaired = render(answer, [claim], [{'citations': [2], 'unsupported': False}])
    assert repaired == 'Virginia has 34 state parks according to evidence [2].'
    assert strip_citations(repaired) == strip_citations(answer)
    assert 'and .' not in repaired


def test_citation_only_render_preserves_factual_qualifiers():
    answer = ('Virginia has 34 state parks [1] and [2]. The parks are managed by '
              'the Department of Conservation and Recreation and the Department of Forestry [1].')
    claims = segment(answer)
    repaired = render(answer, claims, [{'citations': [2], 'unsupported': False}] * 2)
    assert 'Department of Conservation and Recreation and the Department of Forestry' in repaired
    assert strip_citations(repaired) == strip_citations(answer)


def test_atomic_validation_rejects_omitted_departments_and_qualifier():
    source = ('This count is explicitly stated in both sources as "34 Virginia state parks" '
              'managed by the Department of Conservation and Recreation and the Department of Forestry.')
    assert atom_issue(source, ['This count is explicitly stated in both sources as "34 Virginia state parks".']) == 'omitted_content_word'
    assert atom_issue('Ada first managed the park.', ['Ada managed the park.']) == 'omitted_content_word'


def test_primary_aggregation_pools_counts_instead_of_macro_averaging():
    def record(supported, unsupported, correct, citations, supported_cited):
        return {'method': 'UNCHANGED', 'metrics': {'counts': {
            'evaluable_claims': supported + unsupported, 'supported_kept': supported,
            'unsupported_kept': unsupported, 'contradicted_kept': 0,
            'correct_citations': correct, 'citations': citations,
            'supported_cited': supported_cited}}}
    rows, counts = aggregate([record(1, 0, 1, 1, 1), record(1, 8, 1, 9, 1)])
    assert rows[0]['faithfulness'] == .2  # macro would be (1 + 1/9) / 2
    assert rows[0]['unsupported_claim_rate'] == .8
    assert counts['UNCHANGED']['evaluable_claims'] == 10
