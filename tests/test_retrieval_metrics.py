import pytest

from citerepair.evaluation import retrieval_metrics


def test_gold_based_rank_metrics_are_conditional():
    docs = [{'source_id': 'wrong'}, {'source_id': 'right'}, {'source_id': 'also-right'}]
    assert retrieval_metrics(docs, None) is None
    assert retrieval_metrics(docs, []) is None
    result = retrieval_metrics(docs, {'right', 'also-right'})
    assert result['precision_at_k'] == pytest.approx(2 / 3)
    assert result['recall_at_k'] == 1
    assert result['mrr_at_k'] == .5
    assert 0 < result['ndcg_at_k'] < 1
