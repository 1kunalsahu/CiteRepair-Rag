from citerepair.analysis import latency_summary


def test_latency_summary_uses_questions_not_claims():
    result = latency_summary([{'elapsed_seconds': 1, 'initial': {'claims': [1, 2]}},
                              {'elapsed_seconds': 3, 'initial': {'claims': [1]}}])
    assert result['n_questions'] == 2
    assert result['mean_seconds'] == 2
    assert result['median_seconds'] == 2
    assert result['p95_seconds'] > 2
