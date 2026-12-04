from citerepair.ragtruth_eval import score


def test_case_protocol_and_word_overlap_are_separately_labeled():
    rows = [
        {'id': 'a', 'source_id': '1', 'split': 'test', 'response': 'Good bad fact',
         'labels': [{'start': 5, 'end': 8, 'implicit_true': True}]},
        {'id': 'b', 'source_id': '2', 'split': 'test', 'response': 'All good', 'labels': []},
    ]
    predictions = [
        {'id': 'a', 'claims': [{'start': 5, 'end': 8, 'predicted_hallucination': True}]},
        {'id': 'b', 'claims': [{'start': 0, 'end': 8, 'predicted_hallucination': False}]},
    ]
    result = score(rows, predictions, {'1': 'QA', '2': 'Summary'})
    assert result['groups']['overall']['case_detection']['f1'] == 1
    assert result['groups']['overall']['word_overlap_proxy']['f1'] == 1
    assert result['groups']['overall']['character_overlap_proxy']['f1'] == 1
    assert result['groups']['QA']['implicit_true_cases'] == 1
