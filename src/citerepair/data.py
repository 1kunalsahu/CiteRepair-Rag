"""Pinned-source downloads, schema checks, ALCE and RAGTruth adapters."""
import json
import tarfile
from pathlib import Path
import requests
from .storage import ROOT, file_digest, read_json, write_json


def download(url, path, expected=None):
    path = Path(path)
    if path.exists() and (not expected or file_digest(path) == expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with temp.open('wb') as f:
            for block in response.iter_content(1024 * 1024):
                f.write(block)
    if expected and file_digest(temp) != expected:
        raise ValueError('Download checksum mismatch: ' + url)
    temp.replace(path)


def prepare():
    base = ROOT / 'data'
    archive = base / 'raw' / 'ALCE-data.tar'
    expected = 'eda837bf659a91b3648dc6e7ab6b17197664d93593857e8fdf3800b6aa6a98f0'
    download('https://huggingface.co/datasets/princeton-nlp/ALCE-data/resolve/main/ALCE-data.tar', archive, expected)
    extracted = base / 'raw' / 'alce'
    extracted.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        # Only JSON files; reject links and path traversal, even in trusted archives.
        for member in tar:
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            target = (extracted / member.name).resolve()
            if not target.is_relative_to(extracted.resolve()):
                raise ValueError('Unsafe archive member')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with tar.extractfile(member) as src, target.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src, dst)
    manifest = {'alce_archive_sha256': expected, 'datasets': {}}
    for name in ['asqa', 'eli5']:
        candidates = sorted(extracted.rglob(name + '*gtr*top100*.json'))
        if not candidates:
            candidates = sorted(extracted.rglob(name + '*top100*.json'))
        if not candidates:
            raise RuntimeError(f'No ALCE {name} retrieval file found; inspect archive')
        source = candidates[0]
        rows = read_json(source)
        if isinstance(rows, dict):
            rows = rows['data']
        normalized = []
        for i, row in enumerate(rows):
            if not row.get('question') or not row.get('docs'):
                raise ValueError(f'Invalid {name} row {i}')
            docs = [{'id': j + 1, 'source_id': str(d.get('id', j)), 'title': d.get('title', ''), 'text': d['text']} for j, d in enumerate(row['docs'])]
            normalized.append({'id': str(row.get('id', row.get('sample_id', i))), 'question': row['question'], 'docs': docs, 'answers': row.get('answers', []), 'reference': row.get('answer', ''), 'qa_pairs': row.get('qa_pairs', [])})
        if len({r['id'] for r in normalized}) != len(normalized):
            raise ValueError('Duplicate question IDs')
        destination = base / (name + '.json')
        write_json(destination, normalized)
        manifest['datasets'][name] = {'source': str(source.relative_to(ROOT)), 'count': len(rows), 'sha256': file_digest(destination), 'retrieval_scope': 'reranking ALCE supplied candidate pool, not full Wikipedia retrieval'}
    import subprocess
    revision = subprocess.check_output(['git', 'ls-remote', 'https://github.com/ParticleMedia/RAGTruth.git', 'HEAD'], text=True).split()[0]
    for name in ['response', 'source_info']:
        path = base / 'ragtruth' / (name + '.jsonl')
        download(f'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{revision}/dataset/{name}.jsonl', path)
        count = 0
        with path.open(encoding='utf-8') as f:
            for line in f:
                json.loads(line)
                count += 1
        manifest['datasets']['ragtruth_' + name] = {'revision': revision, 'count': count, 'sha256': file_digest(path)}
    write_json(base / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2))


def load(name):
    manifest = read_json(ROOT / 'data' / 'manifest.json')
    path = ROOT / 'data' / (name + '.json')
    if file_digest(path) != manifest['datasets'][name]['sha256']:
        raise ValueError('Dataset changed after validation')
    return read_json(path)
