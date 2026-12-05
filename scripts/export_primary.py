"""Export primary comparison from a versioned stored reevaluation/replay."""
import argparse
from citerepair.primary_reporting import write_primary
from citerepair.storage import ROOT, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--source', choices=['primary-replay-v2', 'primary-reevaluation-v2'],
                        default='primary-replay-v2')
    args = parser.parse_args()
    folder = ROOT / 'results' / args.run_id
    data = read_json(folder / (args.source + '.json'))
    destination = folder / ('primary-v2' if args.source == 'primary-replay-v2'
                            else 'primary-reevaluation-v2')
    write_primary(destination, data['records'], {
        key: value for key, value in data.items() if key != 'records'})
    print(destination)


if __name__ == '__main__':
    main()
