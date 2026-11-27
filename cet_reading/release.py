"""A verified release identity shared by the launcher, status endpoint and CLI."""
import json
import os
from pathlib import Path

from .data import DataError, read_json
from .model_bundle import file_hash, load_bundle

ROOT = Path(__file__).resolve().parents[1]


def inside(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise DataError('Release paths must be relative to the project')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise DataError('Release path escapes the project')
    return path


def verify(manifest_path, root=ROOT):
    root = Path(root).resolve()
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_relative_to(root):
        raise DataError('Release manifest must stay inside the project')
    manifest = read_json(manifest_path)
    if manifest.get('schema_version') != 1:
        raise DataError('Unsupported release schema')
    if (not all(isinstance(manifest.get(k), str) and manifest[k] for k in ('release_id', 'dataset', 'model_dir', 'model_version'))
            or not isinstance(manifest.get('files_sha256'), dict)):
        raise DataError('Incomplete release identity or checksum map')
    dataset_path = inside(root, manifest['dataset'])
    model_dir = inside(root, manifest['model_dir'])
    for relative, expected in manifest['files_sha256'].items():
        if file_hash(inside(root, relative)) != expected:
            raise DataError(f'Release checksum mismatch: {relative}')
    required = {manifest['dataset'], (Path(manifest['model_dir']) / 'manifest.json').as_posix(),
                (Path(manifest['model_dir']) / 'model.joblib').as_posix()}
    if not required <= manifest['files_sha256'].keys():
        raise DataError('Release is missing dataset or model hashes')
    _, info = load_bundle(read_json(dataset_path), model_dir)
    if info['version'] != manifest['model_version']:
        raise DataError('Release model version differs from model manifest')
    return manifest


def current(root=ROOT):
    root = Path(root)
    pointer = read_json(root / 'annotations/releases/current.json')
    path = inside(root, pointer['manifest'])
    if file_hash(path) != pointer['sha256']:
        raise DataError('Current release manifest checksum mismatch')
    return verify(path, root)


def create(dataset, model_dir, output, *, release_id, evaluations=None, extra_files=None, root=ROOT):
    root = Path(root).resolve()
    dataset, model_dir, output = (Path(p).resolve() for p in (dataset, model_dir, output))
    for path in (dataset, model_dir, output):
        if not path.is_relative_to(root):
            raise DataError('Release inputs and output must stay inside the project')
    _, info = load_bundle(read_json(dataset), model_dir)
    files = [dataset, model_dir / 'manifest.json', model_dir / 'model.joblib']
    for record in evaluations or []:
        files.append(inside(root, record['path']))
    files.extend(inside(root, relative) for relative in extra_files or [])
    manifest = {
        'schema_version': 1, 'release_id': release_id,
        'dataset': dataset.relative_to(root).as_posix(),
        'model_dir': model_dir.relative_to(root).as_posix(), 'model_version': info['version'],
        'files_sha256': {p.relative_to(root).as_posix(): file_hash(p) for p in files},
        'evaluations': evaluations or [], 'independent_human_evaluation': 'pending',
        'performance_claim': 'Development diagnostics only; no demonstrated learning gain.',
        'previous_holdout': 'AI simulation results inspected; new tuning needs a new independent test.',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return verify(output, root)


def activate(manifest_path, root=ROOT):
    root = Path(root).resolve()
    path = Path(manifest_path).resolve()
    manifest = verify(path, root)
    pointer = root / 'annotations/releases/current.json'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temporary = pointer.with_suffix('.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump({'manifest': path.relative_to(root).as_posix(), 'sha256': file_hash(path)}, stream, indent=2)
        stream.write('\n')
    os.replace(temporary, pointer)
    return manifest
