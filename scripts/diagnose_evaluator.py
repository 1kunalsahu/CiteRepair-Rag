"""Read-only, same-ID CUDA diagnostic for stored smoke evidence."""
import json
import re
from pathlib import Path

from citerepair.factual import evidence_span
from citerepair.models import HuggingFace, revision
from citerepair.storage import ROOT


def main():
    row = json.loads((ROOT / 'results/smoke-contrastive-final/questions/d55ae894cdbbd2ed416e.json').read_text(encoding='utf-8'))
    cfg = json.loads((ROOT / 'configs/default.json').read_text(encoding='utf-8'))
    hf = HuggingFace(cfg)
    output = {'question_id': row['id'], 'models': {}, 'cases': []}
    for name in (cfg['nli_model'], cfg['evaluator_model']):
        from transformers import AutoConfig, AutoTokenizer
        config = AutoConfig.from_pretrained(name, revision=revision(name), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision(name), local_files_only=True)
        output['models'][name] = {'revision': revision(name), 'id2label': config.id2label, 'max_length': tokenizer.model_max_length}
        prepared = []
        for claim in row['initial']['claims']:
            for doc in row['docs']:
                text = doc['text']
                stored = row['features'][claim['id']][doc['id'] - 1]['evidence_span']
                variants = {
                    'full': text,
                    'stored_span': text[stored['start']:stored['end']],
                    'selected_span': evidence_span(claim['text'], text)['text'],
                }
                title, _, body = text.partition('\n')
                sentences = re.split(r'(?<=[.!?])\s+', body)
                anchors = set(re.findall(r'\w+', claim['text'].casefold()))
                best = max(sentences, key=lambda s: len(anchors & set(re.findall(r'\w+', s.casefold()))))
                variants['sentence'] = best
                variants['title_sentence'] = title + '. ' + best
                variants['title_selected_span'] = title + '. ' + variants['selected_span']
                for kind, premise in variants.items():
                    pair = (premise, claim['text'])
                    token_count = len(tokenizer(*pair, truncation=False)['input_ids'])
                    prepared.append((pair, {'model': name, 'claim': claim['id'], 'doc': doc['id'], 'variant': kind,
                                            'premise': premise, 'tokens': token_count}))
        probabilities = hf.classify([pair for pair, _ in prepared], name)
        for (_, case), probability in zip(prepared, probabilities, strict=True):
            output['cases'].append({**case, 'probabilities': probability})
    path = ROOT / 'results/evaluator-diagnostics.json'
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
