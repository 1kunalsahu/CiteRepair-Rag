"""Manual-only synthetic throughput sweep, never research evaluation."""
import argparse
import copy
import time
from citerepair.storage import ROOT, read_json, write_json
from citerepair.gpu import exclusive, Telemetry
from citerepair.models import Ollama


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manual', action='store_true', required=True)
    parser.parse_args()
    cfg = read_json(ROOT / 'configs/default.json')
    output = ROOT / 'results/gpu-benchmark'
    results = []
    with exclusive(), Telemetry(output / 'telemetry.csv'):
        for context in [1024, 2048, 4096]:
            for batch in [32, 64, 128, 256]:
                candidate = copy.deepcopy(cfg)
                candidate.update(context=context, num_batch=batch)
                llm = Ollama(candidate)
                record = {'requested_context': context, 'requested_batch': batch, 'scope': 'synthetic validation only'}
                try:
                    llm.load()
                    prompt = 'Explain in about 120 words how rain forms. Use complete sentences.'
                    for repeat in range(4):
                        llm.chat(prompt)
                    record.update(events=llm.events, actual_options=llm.options)
                except Exception as exc:
                    record['error'] = repr(exc)
                finally:
                    llm.unload_all()
                results.append(record)
                write_json(output / 'measurements.json', results)
    # No automatic config changes: compare speed with context adequacy and thermals manually.


if __name__ == '__main__':
    main()
