import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def code_digest():
    return digest({str(p.relative_to(ROOT)): file_digest(p) for p in sorted((ROOT / 'src').rglob('*.py'))})


class Cache:
    def __init__(self, namespace):
        self.directory = ROOT / 'cache' / namespace

    def get_or_compute(self, identity, compute):
        from filelock import FileLock
        path = self.directory / (digest(identity) + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + '.lock'):
            if path.exists():
                return read_json(path)
            value = compute()
            write_json(path, value)
            return value
