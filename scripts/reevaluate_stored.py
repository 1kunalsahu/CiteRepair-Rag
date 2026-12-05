"""Reevaluate stored questions without generating or retrieving new examples."""
import argparse

from citerepair.claims import Claim, render
from citerepair.evaluation import evaluate
from citerepair.factual import nli_premise
from citerepair.gpu import exclusive
from citerepair.models import HuggingFace, Ollama, revision
from citerepair.repair import build_features, select, verify_joint_selection
from citerepair.storage import ROOT, code_digest, read_json, write_json


def reevaluate(run_id: str, replay: bool = False):
    folder = ROOT / 'results' / run_id
    manifest = read_json(folder / 'manifest.json')
    cfg = manifest['config']
    records = []
    with exclusive():
        Ollama(cfg).unload_all()
        hf = HuggingFace(cfg)
        for path in sorted((folder / 'questions').glob('*.json')):
            row = read_json(path)
            claims = [Claim(**c) for c in row['initial']['claims']]
            docs = row['docs']
            pairs = [(nli_premise(atom, doc)['premise'], atom)
                     for claim in claims for atom in claim.atoms for doc in docs]
            probabilities = hf.classify(pairs, cfg['evaluator_model'])
            baseline = [{'citations': c.citations, 'unsupported': False, 'reason': 'unchanged'} for c in claims]
            outputs = {'UNCHANGED': {'answer': row['initial']['answer'], 'decisions': baseline}}
            if replay:
                features = build_features(claims, docs, hf, cfg)
                for method in row['outputs']:
                    decisions = [select(method, claim, edge, cfg) for claim, edge in zip(claims, features, strict=True)]
                    if method in ('MEGCR', 'SCCR', 'SCCR_FULL', 'SCCR_LITE'):
                        decisions = [verify_joint_selection(decision, claim, docs, hf, cfg)
                                     for decision, claim in zip(decisions, claims, strict=True)]
                    critic = row['mode'] == 'citation+critic'
                    outputs[method] = {'answer': render(row['initial']['answer'], claims, decisions,
                                                        critic, cfg['critic_action']), 'decisions': decisions}
            else:
                outputs.update(row['outputs'])
            for method, output in outputs.items():
                removed = (row['mode'] == 'citation+critic' and
                           (cfg['critic_action'] == 'remove' or method == 'CRITIC_DELETE_INSPIRED'))
                metrics = evaluate(row['initial']['answer'], output['answer'], claims, output['decisions'], docs,
                                   probabilities, cfg, removed=removed)
                records.append({'question_id': row['id'], 'method': method, 'metrics': metrics,
                                'decisions': output['decisions'] if replay else None})
    result = {'run_id': run_id, 'scope': 'stored-answer reevaluation; no new ASQA question or generation',
              'evaluator_version': 'title-aware-span-nli-v2', 'code_digest': code_digest(),
              'evaluator_model': cfg['evaluator_model'], 'evaluator_revision': revision(cfg['evaluator_model']),
              'critic_action': cfg['critic_action'],
              'entailment_threshold': cfg['entailment_threshold'],
              'contradiction_threshold': cfg['contradiction_threshold'],
              'contradiction_detection_threshold': cfg['contradiction_detection_threshold'],
              'definitions': {'faithfulness': 'supported kept claims / evaluable kept claims',
                              'unsupported_claim_rate': '(unsupported + contradicted kept claims) / evaluable kept claims',
                              'citation_precision': 'citations in a minimal sufficient atomic-evidence cover / cited references',
                              'citation_recall': 'supported kept claims with sufficient assigned citations / supported kept claims',
                              'citation_f1': 'harmonic mean of citation precision and recall; null if either undefined'},
              'records': records}
    destination = folder / ('primary-replay-v2.json' if replay else 'primary-reevaluation-v2.json')
    if destination.exists():
        raise FileExistsError(destination)
    write_json(destination, result)
    if replay:
        from citerepair.primary_reporting import write_primary
        write_primary(folder / 'primary-v2', records, {
            'run_id': run_id, 'scope': 'stored draft/evidence replay on one reserved ASQA ID',
            'evaluator_model': cfg['evaluator_model'],
            'evaluator_revision': revision(cfg['evaluator_model']),
            'evaluator_version': 'title-aware-span-nli-v2',
            'thresholds': {key: cfg[key] for key in
                           ('entailment_threshold', 'contradiction_threshold',
                            'contradiction_detection_threshold')},
            'definitions': result['definitions']})
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--replay', action='store_true', help='Rerun repair selectors over stored draft/evidence')
    args = parser.parse_args()
    print(reevaluate(args.run_id, args.replay))
