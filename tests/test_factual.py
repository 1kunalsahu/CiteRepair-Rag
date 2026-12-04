from citerepair.factual import assess, evidence_span, verified_perturbation


def test_numbers_dates_quantities_and_named_entities():
    claim = 'Marie Curie was born on 7 November 1867 and weighed 55 kg.'
    good = 'Marie Curie was born on 7 November 1867 and weighed 55 kg.'
    bad = 'Marie Curie was born on 7 November 1870 and weighed 60 kg.'
    assert assess(claim, good)['mismatch'] == 0
    result = assess(claim, bad)
    assert result['missing']['numbers']
    assert result['missing']['dates']
    assert result['missing']['quantities']
    assert 'same-entity-relation-different-date' in result['conflicts']


def test_negation_relationship_qualifier_and_no_false_contradiction():
    claim = 'Acme did not release the first Atlas device.'
    same_anchor = 'Acme released the Atlas device.'
    unrelated = 'Borealis released the first Atlas device.'
    result = assess(claim, same_anchor)
    assert 'same-entity-relation-opposite-polarity' in result['conflicts']
    assert 'qualifiers' in result['missing']
    assert not assess(claim, unrelated)['conflicts']


def test_span_offsets_and_long_passage_selection():
    passage = 'Irrelevant background. Ada Lovelace wrote notes in 1843. More unrelated material.'
    span = evidence_span('Ada Lovelace wrote notes in 1843.', passage, max_chars=55)
    assert passage[span['start']:span['end']].strip() == span['text']
    assert '1843' in span['text']


def test_perturbation_only_for_functional_year_relation():
    claim = 'Marie Curie was born in 1867.'
    evidence = 'Marie Curie was born in 1867 in Warsaw.'
    assert verified_perturbation(claim, evidence) == 'Marie Curie was born in 1868.'
    assert verified_perturbation('Marie Curie visited Warsaw in 1867.', evidence) is None
    assert verified_perturbation(claim, 'Another scientist was born in 1867.') is None
