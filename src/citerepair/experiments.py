"""Explicit manual modes and a persistent ten-question smoke ledger."""
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata
from filelock import FileLock
from .storage import ROOT, read_json, write_json, digest, file_digest, code_digest
from .data import load
from .gpu import exclusive, Telemetry
from .models import Ollama
from .pipeline import run_question
from .repair import METHODS, CORE_METHODS, BASELINES


def enforce(mode, dataset, count, manual, methods, cfg):
    if mode != 'smoke' and not manual:
        raise ValueError('Non-smoke experiments require explicit --manual')
    if mode == 'smoke':
        if dataset != 'asqa' or count is None or not 1 <= count <= 10:
            raise ValueError('Smoke permits only 1-10 ASQA questions')
        if cfg['primary_model'] != 'qwen3:4b' or cfg['ablation'] != 'none' or cfg.get('calibration'):
            raise ValueError('Smoke cannot perform cross-model, ablation or calibration experiments')
        if cfg.get('retrieval_mode', 'hybrid') != 'hybrid':
            raise ValueError('Smoke requires the configured hybrid retrieval pipeline')
        if any(method in ('BERTSCORE_INSPIRED', 'LLM_SELECT_INSPIRED', 'CRITIC_DELETE_INSPIRED') for method in methods):
            raise ValueError('Comparison baselines require a manually initiated non-smoke run')
        if not set(methods).issubset(METHODS + BASELINES):
            raise ValueError('Unknown method')


def reserve_smoke(rows, dataset_sha, root=ROOT):
    ledger = root / 'results' / 'smoke-budget.json'
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ledger) + '.lock'):
        data = read_json(ledger) if ledger.exists() else {'dataset_sha': dataset_sha, 'ids': []}
        if data['dataset_sha'] != dataset_sha:
            raise ValueError('Smoke dataset identity changed; manual investigation required')
        ids = list(dict.fromkeys(data['ids'] + [r['id'] for r in rows]))
        if len(ids) > 10:
            raise ValueError('Persistent automatic smoke budget exhausted')
        data['ids'] = ids
        write_json(ledger, data)


def run(cfg, dataset='asqa', count=1, methods=None, operating_mode='citation-only', run_mode='smoke', manual=False, run_id='smoke', resume=False):
    methods = list(dict.fromkeys(['UNCHANGED'] + (methods or CORE_METHODS)))
    enforce(run_mode, dataset, count, manual, methods, cfg)
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_id):
        raise ValueError('Run ID must contain only letters, digits, hyphen and underscore')
    rows = load(dataset)
    if count is not None:
        if count < 1 or count > len(rows):
            raise ValueError('Question count out of range')
        rows = rows[:count]
    sha = file_digest(ROOT / 'data' / (dataset + '.json'))
    if cfg.get('calibration'):
        calibrated_ids = set(read_json(cfg['calibration'])['question_ids'])
        if calibrated_ids.intersection(r['id'] for r in rows):
            raise ValueError('Calibration and evaluation question IDs overlap')
    if run_mode == 'smoke':
        reserve_smoke(rows, sha)
    directory = ROOT / 'results' / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive(), FileLock(str(directory / 'run.lock'), timeout=0):
        llm = Ollama(cfg)
        tags = llm.request('/api/tags')['models']
        model = next((m for m in tags if m['name'] == cfg['primary_model']), None)
        if not model:
            raise ValueError('Required Ollama model not downloaded')
        provenance = {'config': cfg, 'dataset': dataset, 'dataset_sha256': sha, 'model_digest': model['digest'], 'hf_models': read_json(ROOT / 'models' / 'manifest.json'), 'source_sha256': code_digest(), 'methods': methods, 'operating_mode': operating_mode, 'run_mode': run_mode, 'question_ids': [r['id'] for r in rows]}
        state_path = directory / 'checkpoint.json'
        identity = digest(provenance)
        if state_path.exists():
            if not resume:
                raise ValueError('Run exists; use --resume or a new --run-id')
            state = read_json(state_path)
            if state['identity'] != identity:
                raise ValueError('Cannot resume with changed data, code, models or configuration')
        else:
            state = {'identity': identity, 'completed': {}, 'failed': {}, 'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat()}
            write_json(directory / 'manifest.json', provenance)
        state['status'] = 'running'
        write_json(state_path, state)
        with Telemetry(directory / ('telemetry-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '.csv')):
            try:
                for row in rows:
                    key = digest(row['id'])[:20]
                    output = directory / 'questions' / (key + '.json')
                    if row['id'] in state['completed']:
                        if not output.exists() or file_digest(output) != state['completed'][row['id']]:
                            raise ValueError('Checkpoint output missing or changed')
                        print('RESUME verified completed question', row['id'], flush=True)
                        continue
                    print('START', row['id'], flush=True)
                    try:
                        result = run_question(row, cfg, methods, operating_mode, provenance)
                        write_json(output, result)
                        state['completed'][row['id']] = file_digest(output)
                        state['failed'].pop(row['id'], None)
                        write_json(state_path, state)
                        print('DONE', row['id'], 'seconds', round(result['elapsed_seconds'], 2), flush=True)
                    except Exception as exc:
                        state['failed'][row['id']] = {'reason': repr(exc),
                                                    'utc': datetime.now(timezone.utc).isoformat(),
                                                    'llm_events': getattr(exc, 'llm_events', [])}
                        write_json(state_path, state)
                        print('FAILED', row['id'], repr(exc), flush=True)
                state['status'] = ('complete' if len(state['completed']) == len(rows)
                                   else 'partial' if state['completed'] else 'failed')
            except BaseException:
                state['status'] = 'interrupted'
                raise
            finally:
                state['coverage'] = {'requested': len(rows), 'completed': len(state['completed']),
                                     'failed': len(state['failed']),
                                     'remaining': len(rows) - len(state['completed']) - len(state['failed'])}
                write_json(state_path, state)
                llm.unload_all()
        print('RUN STATUS', state['status'], 'COVERAGE', state['coverage'], flush=True)
    return directory
