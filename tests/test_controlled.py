from citerepair.controlled import variants


def test_controlled_variants_preserve_original_and_record_mutations():
    claim = 'Ada was born in 1991 and has 34 medals.'
    rows = variants(claim, 1, 2, 42)
    by_type = {row['type']: row for row in rows}
    assert {'wrong_citation', 'missing_citation', 'entity_replacement',
            'date_corruption', 'numerical_corruption', 'negation_corruption',
            'irrelevant_evidence_injection'} <= by_type.keys()
    assert all(row['original_claim'] == claim and row['original_citations'] == [1] for row in rows)
    assert by_type['wrong_citation']['corrupted_citations'] == [2]
    assert by_type['date_corruption']['corrupted_claim'] != claim
    assert rows == variants(claim, 1, 2, 42)
