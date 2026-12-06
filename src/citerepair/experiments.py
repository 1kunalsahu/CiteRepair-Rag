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
from .repair import METHODS, CORE_METHODS, BASELINES, EACR_METHODS


def reusable_answers(source_run_id, provenance, root=ROOT):
    """Reuse only verified completed answer responses, never old repair outputs."""
    if not source_run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in source_run_id):
        raise ValueError('Invalid answer reuse run ID')
    source = root / 'results' / source_run_id
    old = read_json(source / 'manifest.json')
    state = read_json(source / 'checkpoint.json')
    # Answer prompts do not depend on method, operating mode, critic action or
    # the EACR citation selector; full prompts are still byte-compared later.
    # Every reused prompt is compared byte-for-byte during run_question.
    fields = ('dataset', 'dataset_sha256', 'model_digest', 'hf_models',
              'run_mode', 'question_ids')
    if any(old[key] != provenance[key] for key in fields):
        raise ValueError('Answer reuse requires identical data, model and question IDs')
    def generation_config(config):
        return {key: value for key, value in config.items()
                if key not in ('critic_action', 'critic_calibration', 'eacr_selector')}
    if generation_config(old['config']) != generation_config(provenance['config']):
        raise ValueError('Answer reuse requires identical generation and retrieval configuration')
    records = {}
    for question_id in provenance['question_ids']:
        stored = None
        if question_id in state['completed']:
            path = source / 'questions' / (digest(question_id)[:20] + '.json')
            if file_digest(path) != state['completed'][question_id]:
                raise ValueError(f'Historical result hash changed: {question_id}')
            stored = read_json(path)
            if stored['id'] != question_id or stored['provenance'] != old:
                raise ValueError(f'Historical result provenance changed: {question_id}')
            events = stored['initial']['llm_events']
        elif question_id in state['failed']:
            events = state['failed'][question_id]['llm_events']
        else:
            continue
        answers = [e for e in events if e.get('purpose') == 'answer' and
                   e.get('done_reason') == 'stop' and not e.get('failure')]
        if not answers:
            continue
        relative = Path(answers[-1]['inference_log'])
        path = (root / relative).resolve()
        if not path.is_relative_to((root / 'logs' / 'inference').resolve()):
            raise ValueError('Historical inference log path escaped logs/inference')
        entry = read_json(path)
        request, response = entry['request'], entry['response']
        if (request.get('model') != provenance['config']['primary_model'] or
                response.get('model') != request['model'] or response.get('done_reason') != 'stop' or
                response.get('prompt_eval_count', 0) >= request['options']['num_ctx'] - 128):
            raise ValueError(f'Historical answer is incomplete or incompatible: {question_id}')
        content = response['response']
        answer = content.rsplit('</think>', 1)[1].strip() if '</think>' in content else content.strip()
        if not answer or '<think>' in answer or (stored and answer != stored['initial']['answer']):
            raise ValueError(f'Historical answer text cannot be verified: {question_id}')
        records[question_id] = {'prompt': request['prompt'], 'answer': answer,
                                'log_sha256': file_digest(path),
                                'source': f'{source_run_id}:{question_id}'}
    return records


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


def run(cfg, dataset='asqa', count=1, methods=None, operating_mode='citation-only', run_mode='smoke', manual=False, run_id='smoke', resume=False, reuse_answers_from=None, start=0, question_ids_file=None):
    methods = list(dict.fromkeys(['UNCHANGED'] + (methods or CORE_METHODS)))
    if set(methods) & set(EACR_METHODS) and (run_mode == 'smoke' or not manual):
        raise ValueError('EACR variants require an explicit manual non-smoke research run')
    if set(methods) & (set(EACR_METHODS) - {'EACR_CITATION'}) and operating_mode != 'citation+critic':
        raise ValueError('EACR edit variants require manual citation+critic mode')
    if question_ids_file and (run_mode == 'smoke' or not manual or dataset != 'asqa'):
        raise ValueError('Explicit ASQA cohort files require a manual non-smoke run')
    if question_ids_file and (start != 0 or count not in (1, None)):
        raise ValueError('A cohort file defines its own questions; omit --start and --count')
    if 'SCCR_CRITIC' in methods and (run_mode == 'smoke' or not manual or operating_mode != 'citation+critic'
                                     or cfg['critic_action'] != 'remove' or 'SCCR' not in methods):
        raise ValueError('SCCR_CRITIC requires a manual non-smoke citation+critic removal run paired with SCCR')
    if 'SCCR_CRITIC_EXPERIMENTAL' in methods and (run_mode == 'smoke' or not manual or
                                                  operating_mode != 'citation+critic' or 'SCCR' not in methods):
        raise ValueError('Experimental critic requires a manual non-smoke paired citation+critic run')
    if ('SCCR_CRITIC_EXPERIMENTAL' in methods and cfg['critic_action'] == 'remove' and
            not cfg.get('critic_calibration')):
        raise ValueError('Experimental critic removal requires development calibration before generation')
    enforce(run_mode, dataset, count, manual, methods, cfg)
    if start < 0 or (run_mode == 'smoke' and start != 0):
        raise ValueError('Start must be nonnegative; smoke selection starts at the reserved prefix')
    if reuse_answers_from and (run_mode == 'smoke' or not manual or reuse_answers_from == run_id):
        raise ValueError('Historical answer reuse requires a distinct, manually initiated non-smoke run')
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_id):
        raise ValueError('Run ID must contain only letters, digits, hyphen and underscore')
    rows = load(dataset)
    if question_ids_file:
        from .cohort import validate
        selection = read_json(question_ids_file)
        if selection.get('dataset_sha256') != file_digest(ROOT / 'data/asqa.json'):
            raise ValueError('Cohort dataset digest mismatch')
        rows = validate(selection, rows)
    elif count is not None:
        if count < 1 or start + count > len(rows):
            raise ValueError('Question count out of range')
        rows = rows[start:start + count]
    else:
        rows = rows[start:]
        if not rows:
            raise ValueError('No questions selected')
    sha = file_digest(ROOT / 'data' / (dataset + '.json'))
    if cfg.get('calibration'):
        calibrated_ids = set(read_json(cfg['calibration'])['question_ids'])
        if calibrated_ids.intersection(r['id'] for r in rows):
            raise ValueError('Calibration and evaluation question IDs overlap')
    if cfg.get('critic_calibration'):
        critic_calibration = read_json(cfg['critic_calibration'])
        if (critic_calibration.get('version') != 1 or
                critic_calibration.get('human_adjudicated') is not True or
                not 0 <= critic_calibration.get('risk_threshold', -1) <= 1.01):
            raise ValueError('Invalid human-adjudicated critic calibration')
        calibrated_ids = set(critic_calibration['development_question_ids'])
        if calibrated_ids.intersection(r['id'] for r in rows):
            raise ValueError('Critic development and evaluation question IDs overlap')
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
        provenance = {'config': cfg, 'dataset': dataset, 'dataset_sha256': sha, 'model_digest': model['digest'], 'hf_models': read_json(ROOT / 'models' / 'manifest.json'), 'source_sha256': code_digest(), 'methods': methods, 'operating_mode': operating_mode, 'run_mode': run_mode, 'question_ids': [r['id'] for r in rows], 'answer_reuse_source': reuse_answers_from,
                      'evaluator_protocol': 'title-aware-span-nli-v2',
                      'critic_protocol': 'explicit-conflict-anchor-v2' if 'SCCR_CRITIC_EXPERIMENTAL' in methods else None,
                      'eacr_protocol': 'bounded-evidence-edit-v2-verified-quotes' if set(methods) & set(EACR_METHODS) else None,
                      'cohort_file_sha256': file_digest(question_ids_file) if question_ids_file else None,
                      'critic_calibration_sha256': file_digest(cfg['critic_calibration']) if cfg.get('critic_calibration') else None}
        answer_records = reusable_answers(reuse_answers_from, provenance, ROOT) if reuse_answers_from else {}
        if reuse_answers_from:
            missing = set(provenance['question_ids']) - set(answer_records)
            provenance['answer_reuse_log_sha256'] = {key: answer_records[key]['log_sha256']
                                                     for key in provenance['question_ids'] if key in answer_records}
            # Missing records are regenerated and remain explicit in provenance.
            # Failed historical questions have no checkpoint-bound answer events;
            # searching unbound logs would not establish safe reuse.
            provenance['answer_regeneration_ids'] = sorted(missing)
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
                        result = run_question(row, cfg, methods, operating_mode, provenance,
                                              answer_records.get(row['id']))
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
