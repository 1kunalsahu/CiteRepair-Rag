"""Synthetic retry and checkpoint tests; never consume ASQA or GPU budget."""
from contextlib import nullcontext
from pathlib import Path
import pytest

from citerepair import experiments, models
from citerepair.storage import read_json, write_json, file_digest, digest


def config():
    return {'ollama_url': 'http://127.0.0.1:11435', 'primary_model': 'qwen3:4b',
            'context': 4096, 'num_batch': 128, 'max_new_tokens': 1536,
            'retry_context': 8192, 'retry_max_new_tokens': 2048, 'seed': 42}


def response(reason, tokens, content):
    return {'done_reason': reason, 'prompt_eval_count': 100, 'eval_count': tokens,
            'eval_duration': 1_000_000_000, 'response': content}


def test_truncated_answer_retries_with_larger_budget_and_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(models, 'ROOT', tmp_path)
    llm = models.Ollama(config())
    calls = []
    loads = []
    replies = iter([response('length', 1536, 'unfinished reasoning'),
                    response('stop', 130, 'reasoning</think>Paris is in France [1].')])
    monkeypatch.setattr(llm, 'request', lambda endpoint, body: (calls.append(body), next(replies))[1])
    monkeypatch.setattr(llm, 'load', lambda context: loads.append(context))
    assert llm.chat('Question and full evidence', purpose='answer') == 'Paris is in France [1].'
    assert loads == [8192]
    assert [c['options']['num_predict'] for c in calls] == [1536, 2048]
    assert [e['done_reason'] for e in llm.events] == ['length', 'stop']
    assert llm.events[0]['failure'] == 'output_truncated'
    assert all(Path(tmp_path / e['inference_log']).exists() for e in llm.events)


def test_second_truncation_never_returns_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(models, 'ROOT', tmp_path)
    llm = models.Ollama(config())
    replies = iter([response('length', 1536, 'partial'), response('length', 2048, 'partial')])
    monkeypatch.setattr(llm, 'request', lambda endpoint, body: next(replies))
    monkeypatch.setattr(llm, 'load', lambda context: None)
    with pytest.raises(RuntimeError, match='Generation incomplete after 2 attempts'):
        llm.chat('evidence', purpose='atomic_extraction')
    assert len(llm.events) == 2
    assert all(e['failure'] == 'output_truncated' for e in llm.events)


def test_question_failure_preserves_checkpoint_and_resume(tmp_path, monkeypatch):
    root = tmp_path
    (root / 'data').mkdir()
    (root / 'models').mkdir()
    write_json(root / 'data' / 'asqa.json', [{'id': 'q1'}, {'id': 'q2'}])
    write_json(root / 'models' / 'manifest.json', {})
    monkeypatch.setattr(experiments, 'ROOT', root)
    monkeypatch.setattr(experiments, 'load', lambda dataset: [{'id': 'q1'}, {'id': 'q2'}])
    monkeypatch.setattr(experiments, 'exclusive', nullcontext)
    monkeypatch.setattr(experiments, 'code_digest', lambda: 'fixed-source')
    class FakeTelemetry:
        def __init__(self, path):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    class FakeOllama:
        def __init__(self, cfg):
            pass
        def request(self, endpoint):
            return {'models': [{'name': 'qwen3:4b', 'digest': 'fixed-model'}]}
        def unload_all(self):
            pass
    monkeypatch.setattr(experiments, 'Telemetry', FakeTelemetry)
    monkeypatch.setattr(experiments, 'Ollama', FakeOllama)
    attempts = []
    def run_question(row, *args):
        attempts.append(row['id'])
        if row['id'] == 'q2' and attempts.count('q2') == 1:
            raise RuntimeError('synthetic failure')
        return {'id': row['id'], 'elapsed_seconds': 0.1}
    monkeypatch.setattr(experiments, 'run_question', run_question)
    cfg = config()
    experiments.run(cfg, count=2, methods=['UNCHANGED'], run_mode='pilot', manual=True, run_id='synthetic')
    checkpoint = read_json(root / 'results' / 'synthetic' / 'checkpoint.json')
    assert checkpoint['status'] == 'partial'
    assert checkpoint['coverage'] == {'requested': 2, 'completed': 1, 'failed': 1, 'remaining': 0}
    assert 'q1' in checkpoint['completed'] and 'q2' in checkpoint['failed']
    experiments.run(cfg, count=2, methods=['UNCHANGED'], run_mode='pilot', manual=True,
                    run_id='synthetic', resume=True)
    checkpoint = read_json(root / 'results' / 'synthetic' / 'checkpoint.json')
    assert checkpoint['status'] == 'complete'
    assert checkpoint['failed'] == {}
    assert attempts == ['q1', 'q2', 'q2']
    with pytest.raises(ValueError, match='Cannot resume with changed'):
        experiments.run({**cfg, 'context': 8192}, count=2, methods=['UNCHANGED'],
                        run_mode='pilot', manual=True, run_id='synthetic', resume=True)


def test_answer_reuse_checks_source_hash_and_config(tmp_path):
    old = {'config': config(), 'dataset': 'asqa', 'dataset_sha256': 'data',
           'model_digest': 'model', 'hf_models': {}, 'methods': ['UNCHANGED'],
           'operating_mode': 'citation-only', 'run_mode': 'pilot',
           'question_ids': ['q1'], 'source_sha256': 'old-source'}
    folder = tmp_path / 'results' / 'old'
    folder.mkdir(parents=True)
    write_json(folder / 'manifest.json', old)
    log = tmp_path / 'logs' / 'inference' / 'answer.json'
    write_json(log, {'request': {'model': 'qwen3:4b', 'prompt': 'stored-full-prompt',
                                'options': {'num_ctx': 4096}},
                     'response': {'model': 'qwen3:4b', 'done_reason': 'stop',
                                  'prompt_eval_count': 100,
                                  'response': 'reasoning</think>Answer [1].'}})
    result = {'id': 'q1', 'provenance': old,
              'initial': {'answer': 'Answer [1].',
                          'llm_events': [{'purpose': 'answer', 'done_reason': 'stop',
                                          'inference_log': str(log.relative_to(tmp_path))}]}}
    question = folder / 'questions' / (digest('q1')[:20] + '.json')
    write_json(question, result)
    write_json(folder / 'checkpoint.json', {'completed': {'q1': file_digest(question)}, 'failed': {}})
    current = {**old, 'source_sha256': 'new-source', 'answer_reuse_source': 'old'}
    reused = experiments.reusable_answers('old', current, tmp_path)
    assert reused['q1']['answer'] == 'Answer [1].'
    assert reused['q1']['log_sha256'] == file_digest(log)
    paired = {**current, 'methods': ['UNCHANGED', 'SCCR', 'SCCR_CRITIC'],
              'operating_mode': 'citation+critic',
              'config': {**config(), 'critic_action': 'remove'}}
    assert experiments.reusable_answers('old', paired, tmp_path)['q1']['answer'] == 'Answer [1].'
    with pytest.raises(ValueError, match='identical generation and retrieval'):
        experiments.reusable_answers('old', {**current, 'config': {**config(), 'context': 8192}}, tmp_path)
    write_json(question, {**result, 'id': 'tampered'})
    with pytest.raises(ValueError, match='hash changed'):
        experiments.reusable_answers('old', current, tmp_path)
