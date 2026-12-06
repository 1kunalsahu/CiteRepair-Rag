from citerepair.controlled import variants
from citerepair.controlled_edit import single_edit, deterministic_candidates
from citerepair.controlled_edit import deterministic_propose
from citerepair.claims import Claim


def test_controlled_variants_preserve_original_and_record_mutations():
    claim = 'Ada was born in 1991 and has 34 medals.'
    rows = variants(claim, 1, 2, 42)
    by_type = {row['type']: row for row in rows}
    assert {'wrong_citation', 'missing_citation', 'entity_replacement',
            'date_corruption', 'numerical_corruption', 'negation_corruption',
            'irrelevant_evidence_injection', 'correct_citation',
            'insufficient_evidence'} <= by_type.keys()
    assert all(row['original_claim'] == claim and row['original_citations'] == [1] for row in rows)
    assert by_type['wrong_citation']['corrupted_citations'] == [2]
    assert by_type['date_corruption']['corrupted_claim'] != claim
    assert rows == variants(claim, 1, 2, 42)


def test_relation_variant_and_proper_name_year_is_not_a_date():
    row = variants('Fox 2000 Pictures released the film Soul Food.', 1, 2, 42)
    types = {item['type'] for item in row}
    assert 'date_corruption' not in types
    assert 'numerical_corruption' not in types
    assert 'relation_corruption' in types


def test_bounded_single_edit_guard():
    assert single_edit('Ada was born in 1991.', 'Ada was born in 1992.')
    assert single_edit('Ada was not born in 1991.', 'Ada was born in 1991.')
    assert not single_edit('Ada was born in 1991.', 'Ada died in 1992.')
    assert not single_edit('Ada was born in 1991.', 'Ada was born in 1991.')


def test_grounded_candidates_do_not_use_original_claim():
    doc = {'title': 'Mogadishu', 'text': 'Mogadishu is the capital of Somalia.'}
    assert 'There is a capital called Mogadishu.' in deterministic_candidates(
        'There is not a capital called Mogadishu.', doc)
    doc = {'title': 'Ada', 'text': 'Ada was born in 1991.'}
    assert 'Ada was born in 1991.' in deterministic_candidates('Ada was born in 1992.', doc)


def test_one_source_edit_requires_separate_verifier_support():
    class StubHF:
        def __init__(self, entailment):
            self.entailment = entailment

        def classify(self, pairs, model):
            assert model == 'repair-nli'
            return [{'entailment': self.entailment, 'contradiction': .01, 'neutral': 1 - self.entailment - .01}
                    for _ in pairs]

    claim = Claim(0, 0, 21, 'Ada was born in 1992.', 'Ada was born in 1992.', [1], ['Ada was born in 1992.'])
    docs = [{'id': 1, 'title': 'Ada', 'text': 'Ada was born in 1991.'}]
    cfg = {'nli_model': 'repair-nli', 'entailment_threshold': .75, 'contradiction_threshold': .2}
    assert deterministic_propose(claim, docs, StubHF(.99), cfg)['accepted']
    assert not deterministic_propose(claim, docs, StubHF(.10), cfg)['accepted']
