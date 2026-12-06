import argparse
import json
from pathlib import Path
from .storage import ROOT, read_json, write_json
from .repair import METHODS, CORE_METHODS, BASELINES, ABLATIONS


def prepare_models(cfg):
    from huggingface_hub import HfApi, snapshot_download
    from .gpu import initialize
    initialize()
    manifest_path = ROOT / 'models' / 'manifest.json'
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    for key in ['embedding_model', 'reranker_model', 'nli_model', 'evaluator_model']:
        model = cfg[key]
        rev = manifest.get(model, {}).get('revision') or HfApi().model_info(model).sha
        print('DOWNLOAD', model, rev, flush=True)
        path = snapshot_download(model, revision=rev, ignore_patterns=['*.onnx', '*.h5', '*.msgpack', 'onnx/*', 'openvino/*', '*.ot', '*.tflite'], max_workers=2)
        manifest[model] = {'revision': rev, 'local_cache': path}
        write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description='CiteRepair-RAG; experiments are never launched implicitly')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'default.json')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare-data')
    sub.add_parser('prepare-models')
    sub.add_parser('validate')
    sub.add_parser('public-data-audit')
    sub.add_parser('fever-extract')
    fever = sub.add_parser('fever-validate')
    fever.add_argument('--split', choices=['paper_dev', 'paper_test'], required=True)
    fever.add_argument('--output', type=Path, required=True)
    fever.add_argument('--manual', action='store_true', required=True)
    fever_cal = sub.add_parser('fever-calibrate')
    fever_cal.add_argument('--validation', type=Path, required=True)
    fever_cal.add_argument('--output', type=Path, required=True)
    fever_cal.add_argument('--manual', action='store_true', required=True)
    fever_source = sub.add_parser('fever-controlled-source')
    fever_source.add_argument('--output', type=Path, required=True)
    fever_source.add_argument('--limit', type=int, default=100)
    fever_source.add_argument('--manual', action='store_true', required=True)
    runner = sub.add_parser('run')
    runner.add_argument('--mode', choices=['smoke', 'pilot', 'benchmark'], default='smoke')
    runner.add_argument('--start', type=int, default=0, help='Zero-based dataset offset; manual development/evaluation split')
    runner.add_argument('--question-ids-file', type=Path, help='Source-disjoint predeclared ASQA cohort JSON for manual evaluation')
    runner.add_argument('--dataset', choices=['asqa', 'eli5'], default='asqa')
    group = runner.add_mutually_exclusive_group()
    group.add_argument('--count', type=int, default=1)
    group.add_argument('--all', action='store_true')
    runner.add_argument('--methods', nargs='+', choices=METHODS + BASELINES, default=CORE_METHODS)
    runner.add_argument('--operating-mode', choices=['citation-only', 'citation+critic'], default='citation-only')
    runner.add_argument('--critic-action', choices=['flag', 'remove'], default=None)
    runner.add_argument('--critic-calibration', type=Path, default=None)
    runner.add_argument('--manual', action='store_true')
    runner.add_argument('--run-id', default='smoke')
    runner.add_argument('--resume', action='store_true')
    runner.add_argument('--reuse-answers-from', help='Manual run ID with hash-verified answer logs; repairs are recomputed')
    runner.add_argument('--secondary', action='store_true')
    runner.add_argument('--ablation', choices=ABLATIONS, default='none')
    runner.add_argument('--retrieval-mode', choices=['hybrid', 'vanilla'], default='hybrid')
    runner.add_argument('--eacr-selector', choices=['SCCR', 'CECR', 'MEGCR'], default='SCCR',
                        help='Prespecified EACR citation selector; alternatives are for manual development comparison')
    for command in ['evaluate', 'report', 'update-paper', 'partial-report']:
        p = sub.add_parser(command)
        p.add_argument('--run-id', required=True)
        p.add_argument('--manual', action='store_true', required=True)
    cal = sub.add_parser('calibrate')
    cal.add_argument('--input', type=Path, required=True)
    cal.add_argument('--output', type=Path, default=ROOT / 'configs' / 'calibration.json')
    cal.add_argument('--manual', action='store_true', required=True)
    critic_cal = sub.add_parser('critic-calibrate')
    critic_cal.add_argument('--run-id', required=True)
    critic_cal.add_argument('--labels', type=Path, required=True)
    critic_cal.add_argument('--output', type=Path, required=True)
    critic_cal.add_argument('--manual', action='store_true', required=True)
    critic_export = sub.add_parser('critic-export-dev')
    critic_export.add_argument('--run-id', required=True)
    critic_export.add_argument('--output', type=Path, required=True)
    critic_export.add_argument('--manual', action='store_true', required=True)
    cor = sub.add_parser('corrupt')
    cor.add_argument('--input', type=Path, required=True)
    cor.add_argument('--output', type=Path, required=True)
    cor.add_argument('--manual', action='store_true', required=True)
    controlled = sub.add_parser('controlled-build')
    controlled.add_argument('--input', type=Path, required=True)
    controlled.add_argument('--output', type=Path, required=True)
    controlled.add_argument('--manual', action='store_true', required=True)
    controlled_run = sub.add_parser('controlled-run')
    controlled_run.add_argument('--input', type=Path, required=True)
    controlled_run.add_argument('--output', type=Path, required=True)
    controlled_run.add_argument('--manual', action='store_true', required=True)
    rag = sub.add_parser('ragtruth')
    rag.add_argument('--count', type=int, default=50)
    rag.add_argument('--manual', action='store_true', required=True)
    rag_score = sub.add_parser('ragtruth-score')
    rag_score.add_argument('--predictions', type=Path, required=True)
    rag_score.add_argument('--output', type=Path, required=True)
    rag_score.add_argument('--manual', action='store_true', required=True)
    rag_dev = sub.add_parser('ragtruth-dev')
    rag_dev.add_argument('--output', type=Path, required=True)
    rag_dev.add_argument('--per-group', type=int, default=10)
    rag_dev.add_argument('--manual', action='store_true', required=True)
    eval_v3 = sub.add_parser('evaluator-v3-replay')
    eval_v3.add_argument('--run-id', required=True)
    eval_v3.add_argument('--manual', action='store_true', required=True)
    annotation = sub.add_parser('annotate-export')
    annotation.add_argument('--run-id', required=True)
    annotation.add_argument('--reviewers', type=int, default=2)
    annotation.add_argument('--manual', action='store_true', required=True)
    agreement = sub.add_parser('annotate-agreement')
    agreement.add_argument('--reviewer-1', type=Path, required=True)
    agreement.add_argument('--reviewer-2', type=Path, required=True)
    agreement.add_argument('--output', type=Path, required=True)
    agreement.add_argument('--manual', action='store_true', required=True)
    coverage = sub.add_parser('risk-coverage')
    coverage.add_argument('--adjudicated', type=Path, required=True)
    coverage.add_argument('--private-key', type=Path, required=True)
    coverage.add_argument('--output', type=Path, required=True)
    coverage.add_argument('--manual', action='store_true', required=True)
    stats = sub.add_parser('statistics')
    stats.add_argument('--run-id', required=True)
    stats.add_argument('--metric', default='citation_f1')
    stats.add_argument('--draws', type=int, default=2000)
    stats.add_argument('--manual', action='store_true', required=True)
    official = sub.add_parser('alce-export')
    official.add_argument('--run-id', required=True)
    official.add_argument('--manual', action='store_true', required=True)
    str_em = sub.add_parser('alce-str-em')
    str_em.add_argument('--input', type=Path, required=True)
    str_em.add_argument('--alce-repo', type=Path, required=True)
    str_em.add_argument('--manual', action='store_true', required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    if args.command == 'prepare-data':
        from .data import prepare
        prepare()
    elif args.command == 'prepare-models':
        prepare_models(cfg)
    elif args.command == 'validate':
        from .gpu import initialize
        from .models import Ollama
        print('CUDA UUID:', initialize())
        Ollama(cfg).verify_server()
        print('CUDA-only server log validation passed')
    elif args.command == 'public-data-audit':
        from .public_labels import main as audit_public
        audit_public()
    elif args.command == 'fever-extract':
        from .public_labels import extract_fever_evidence
        print(json.dumps(extract_fever_evidence(), ensure_ascii=True))
    elif args.command == 'fever-validate':
        from .public_protocol import run as validate_fever
        print(validate_fever(args.split, args.output))
    elif args.command == 'fever-calibrate':
        from .public_protocol import calibrate_development
        print(calibrate_development(args.validation, args.output))
    elif args.command == 'fever-controlled-source':
        from .public_protocol import export_controlled_sources
        print(export_controlled_sources(args.output, args.limit, cfg['seed']))
    elif args.command == 'run':
        from .experiments import run
        if args.secondary:
            cfg['primary_model'] = cfg['secondary_model']
        cfg['ablation'] = args.ablation
        cfg['retrieval_mode'] = args.retrieval_mode
        cfg['eacr_selector'] = args.eacr_selector
        if args.critic_action:
            cfg['critic_action'] = args.critic_action
        if args.critic_calibration:
            cfg['critic_calibration'] = str(args.critic_calibration.resolve())
        print(run(cfg, args.dataset, None if args.all else args.count, args.methods, args.operating_mode,
                  args.mode, args.manual, args.run_id, args.resume, args.reuse_answers_from,
                  args.start, args.question_ids_file))
    else:
        from . import analysis
        if args.command == 'statistics':
            from . import statistics
            print(statistics.analyze(args.run_id, args.metric, args.draws, cfg['seed']))
        elif args.command in ('alce-export', 'alce-str-em'):
            from . import alce_official
            if args.command == 'alce-export':
                print(alce_official.export(args.run_id))
            else:
                print(alce_official.run_str_em(args.input, args.alce_repo))
        elif args.command in ('annotate-export', 'annotate-agreement', 'risk-coverage'):
            from . import human
            if args.command == 'annotate-export':
                print(human.export(args.run_id, args.reviewers, cfg['seed']))
            elif args.command == 'annotate-agreement':
                print(human.agreement(args.reviewer_1, args.reviewer_2, args.output))
            else:
                print(human.risk_coverage(args.adjudicated, args.private_key, args.output))
        elif args.command == 'calibrate':
            analysis.calibrate(args.input, args.output)
        elif args.command == 'critic-calibrate':
            from .critic_experimental import calibrate_from_development
            print(calibrate_from_development(args.run_id, args.labels, args.output))
        elif args.command == 'critic-export-dev':
            from .critic_experimental import export_development_labels
            print(export_development_labels(args.run_id, args.output))
        elif args.command == 'corrupt':
            analysis.corrupt(args.input, args.output, cfg['seed'])
        elif args.command == 'controlled-build':
            from .controlled import build
            print(build(args.input, args.output, cfg))
        elif args.command == 'controlled-run':
            from .controlled_run import run as run_controlled
            from .gpu import exclusive
            with exclusive():
                summary = run_controlled(args.input, args.output, cfg)
            print({'output': str(args.output), 'examples': summary['examples'],
                   'source_claims': summary['source_claims']})
        elif args.command == 'ragtruth':
            analysis.ragtruth(cfg, args.count)
        elif args.command == 'ragtruth-score':
            from . import ragtruth_eval
            print(ragtruth_eval.run(args.predictions, args.output))
        elif args.command == 'ragtruth-dev':
            from .ragtruth_dev import run as run_ragtruth_dev
            report = run_ragtruth_dev(args.output, cfg, per_group=args.per_group)
            print({'output': str(args.output), 'cases': len(report['cohort'])})
        elif args.command == 'evaluator-v3-replay':
            from .evaluator_v3 import replay
            result = replay(args.run_id)
            print({'output': result['output'], 'questions': result['questions']})
        else:
            result = analysis.process_run(args.command, args.run_id, cfg)
            if args.command == 'partial-report':
                print(result)


if __name__ == '__main__':
    main()
