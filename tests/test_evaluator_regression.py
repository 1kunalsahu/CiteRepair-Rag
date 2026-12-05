"""Hand-labeled synthetic expectations, independent of repair selections."""
from citerepair.claims import segment
from citerepair.evaluation import evaluate
from citerepair.factual import nli_premise
from citerepair.storage import ROOT, read_json
from citerepair.primary_reporting import aggregate, write_primary


CFG = read_json(ROOT / 'configs/default.json')


def p(entailment=0.01, contradiction=0.01):
    return {'entailment': entailment, 'contradiction': contradiction,
            'neutral': 1 - entailment - contradiction}


def score(answer, docs, probs, citations=None, remove=False, unsupported=False):
    claims = segment(answer)
    decisions = [{'citations': citations if citations is not None else c.citations,
                  'unsupported': unsupported, 'reason': 'test'} for c in claims]
    return evaluate(answer, answer, claims, decisions, docs, probs, CFG, removed=remove)


def test_title_restores_implicit_world_cup_context():
    doc = {'id': 2, 'title': 'FIFA World Cup top goalscorers',
           'text': 'FIFA World Cup top goalscorers\nFontaine holds the record for the most goals scored at a single tournament, with 13 goals in 1958.'}
    selected = nli_premise('Fontaine holds the World Cup single-tournament record with 13 goals in 1958.', doc)
    assert selected['premise'].startswith('FIFA World Cup top goalscorers. ')
    assert 'Fontaine holds the record' in selected['premise']
    assert doc['text'][selected['start']:selected['end']].strip() == selected['text']


def test_supported_claim_and_wrong_citation():
    docs = [{'id': 1, 'text': 'Paris is located in France.'},
            {'id': 2, 'text': 'Berlin is located in Germany.'}]
    metrics = score('Paris is located in France [2].', docs, [p(.99, 0), p()])
    assert (metrics['faithfulness'], metrics['unsupported_claim_rate'], metrics['citation_f1']) == (1, 0, 0)
    assert metrics['claims'][0]['label'] == 'supported'


def test_unsupported_neutral_claim():
    metrics = score('Paris is located on Mars [1].',
                    [{'id': 1, 'text': 'Berlin is located in Germany.'}], [p()])
    assert metrics['claims'][0]['label'] == 'unsupported'
    assert metrics['faithfulness'] == 0 and metrics['unsupported_claim_rate'] == 1
    assert metrics['citation_recall'] is None and metrics['citation_f1'] is None


def test_anchored_contradiction_and_unrelated_hard_negative():
    metrics = score('Paris is located in Germany [1].',
                    [{'id': 1, 'text': 'Paris is located in France.'},
                     {'id': 2, 'text': 'Berlin is located in Germany.'}],
                    [p(0, .99), p(0, .99)])
    assert metrics['claims'][0]['label'] == 'contradicted'
    assert metrics['counts']['contradicted_kept'] == 1
    unrelated = score('Paris is located in Germany [2].',
                      [{'id': 2, 'text': 'Berlin is located in France.'}], [p(0, .99)])
    assert unrelated['claims'][0]['label'] == 'unsupported'


def test_two_atom_joint_cover_and_redundancy():
    claim = segment('Paris is in France and Berlin is in Germany [1, 2].')[0]
    claim.atoms = ['Paris is in France.', 'Berlin is in Germany.']
    docs = [{'id': 1, 'text': 'Paris is in France.'},
            {'id': 2, 'text': 'Berlin is in Germany.'},
            {'id': 3, 'text': 'Paris is in France and Berlin is in Germany.'}]
    probs = [p(.99, 0), p(), p(.99, 0), p(), p(.99, 0), p(.99, 0)]
    decision = [{'citations': [1, 2, 3], 'unsupported': False, 'reason': 'test'}]
    m = evaluate(claim.source, claim.source, [claim], decision, docs, probs, CFG)
    assert m['faithfulness'] == 1 and m['citation_recall'] == 1
    assert m['citation_precision'] == 1 / 3  # [3] alone is a minimal cover.
    assert m['counts']['correct_citations'] == 1
    decision[0]['citations'] = [1, 2]
    m = evaluate(claim.source, claim.source, [claim], decision, docs, probs, CFG)
    assert m['citation_f1'] == 1 and m['counts']['correct_citations'] == 2


def test_flag_does_not_improve_faithfulness_but_removal_can():
    claims = segment('Paris is located in France [1]. London is located on Mars [2].')
    docs = [{'id': 1, 'text': 'Paris is located in France.'}, {'id': 2, 'text': 'London is located in England.'}]
    decisions = [{'citations': [1], 'unsupported': False, 'reason': 'test'},
                 {'citations': [2], 'unsupported': True, 'remove_claim': True, 'reason': 'test'}]
    probs = [p(.99, 0), p(), p(), p()]
    flagged = evaluate('x', 'x', claims, decisions, docs, probs, CFG)
    removed = evaluate('x', 'Paris is located in France [1].', claims, decisions, docs, probs, CFG, removed=True)
    assert (flagged['faithfulness'], flagged['unsupported_claim_rate']) == (.5, .5)
    assert (removed['faithfulness'], removed['unsupported_claim_rate']) == (1, 0)
    assert removed['supported_claim_retention'] == 1


def test_empty_answer_is_undefined_not_perfect():
    claim = segment('Paris is in France [1].')[0]
    m = evaluate(claim.source, '', [claim], [{'citations': [1], 'unsupported': True, 'remove_claim': True, 'reason': 'test'}],
                 [{'id': 1, 'text': 'Paris is in France.'}], [p(.99, 0)], CFG, removed=True)
    assert m['faithfulness'] is None and m['unsupported_claim_rate'] is None
    assert m['citation_f1'] is None and m['supported_claim_retention'] == 0


def test_primary_aggregate_pools_counts_and_rejects_old_schema():
    first = score('Paris is located in France [1].',
                  [{'id': 1, 'text': 'Paris is located in France.'}], [p(.99, 0)])
    second = score('London is located on Mars [1].',
                   [{'id': 1, 'text': 'London is located in England.'}], [p()])
    rows, counts = aggregate([{'method': 'UNCHANGED', 'metrics': first},
                              {'method': 'UNCHANGED', 'metrics': second}])
    assert rows == [{'method': 'UNCHANGED', 'faithfulness': .5,
                     'unsupported_claim_rate': .5, 'citation_f1': 2 / 3}]
    assert counts['UNCHANGED']['evaluable_claims'] == 2


def test_primary_report_files_and_provenance(tmp_path):
    metrics = score('Paris is located in France [1].',
                    [{'id': 1, 'text': 'Paris is located in France.'}], [p(.99, 0)])
    provenance = {'evaluator_version': 'synthetic-v2', 'model_revision': 'fixture',
                  'thresholds': {'entailment': CFG['entailment_threshold']}}
    write_primary(tmp_path, [{'method': 'UNCHANGED', 'metrics': metrics}], provenance)
    assert (tmp_path / 'primary_metrics.csv').read_text(encoding='utf-8').splitlines()[0] == (
        'method,faithfulness,unsupported_claim_rate,citation_f1')
    saved = read_json(tmp_path / 'primary_metrics.json')
    assert saved['provenance'] == provenance
    assert saved['denominators']['UNCHANGED']['evaluable_claims'] == 1
    for stem in ('faithfulness_comparison', 'ucr_comparison',
                 'citation_f1_comparison', 'combined_metrics_comparison'):
        for extension in ('png', 'svg', 'pdf'):
            assert (tmp_path / f'{stem}.{extension}').stat().st_size > 0
