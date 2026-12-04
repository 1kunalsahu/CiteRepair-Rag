import argparse
import json
from pathlib import Path
from .storage import ROOT, read_json, write_json
from .repair import METHODS, BASELINES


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
    runner = sub.add_parser('run')
    runner.add_argument('--mode', choices=['smoke', 'pilot', 'benchmark'], default='smoke')
    runner.add_argument('--dataset', choices=['asqa', 'eli5'], default='asqa')
    group = runner.add_mutually_exclusive_group()
    group.add_argument('--count', type=int, default=1)
    group.add_argument('--all', action='store_true')
    runner.add_argument('--methods', nargs='+', choices=METHODS + BASELINES, default=METHODS)
    runner.add_argument('--operating-mode', choices=['citation-only', 'citation+critic'], default='citation-only')
    runner.add_argument('--manual', action='store_true')
    runner.add_argument('--run-id', default='smoke')
    runner.add_argument('--resume', action='store_true')
    runner.add_argument('--secondary', action='store_true')
    runner.add_argument('--ablation', choices=['none', 'no_dense', 'no_rerank', 'no_semantic', 'no_contrastive', 'no_graph', 'no_selective'], default='none')
    for command in ['evaluate', 'report', 'update-paper']:
        p = sub.add_parser(command)
        p.add_argument('--run-id', required=True)
        p.add_argument('--manual', action='store_true', required=True)
    cal = sub.add_parser('calibrate')
    cal.add_argument('--input', type=Path, required=True)
    cal.add_argument('--output', type=Path, default=ROOT / 'configs' / 'calibration.json')
    cal.add_argument('--manual', action='store_true', required=True)
    cor = sub.add_parser('corrupt')
    cor.add_argument('--input', type=Path, required=True)
    cor.add_argument('--output', type=Path, required=True)
    cor.add_argument('--manual', action='store_true', required=True)
    rag = sub.add_parser('ragtruth')
    rag.add_argument('--count', type=int, default=50)
    rag.add_argument('--manual', action='store_true', required=True)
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
    elif args.command == 'run':
        from .experiments import run
        if args.secondary:
            cfg['primary_model'] = cfg['secondary_model']
        cfg['ablation'] = args.ablation
        print(run(cfg, args.dataset, None if args.all else args.count, args.methods, args.operating_mode, args.mode, args.manual, args.run_id, args.resume))
    else:
        from . import analysis
        if args.command == 'calibrate':
            analysis.calibrate(args.input, args.output)
        elif args.command == 'corrupt':
            analysis.corrupt(args.input, args.output, cfg['seed'])
        elif args.command == 'ragtruth':
            analysis.ragtruth(cfg, args.count)
        else:
            analysis.process_run(args.command, args.run_id, cfg)


if __name__ == '__main__':
    main()
