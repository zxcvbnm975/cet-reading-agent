"""Capture a local baseline and reproduce it from the archived inputs and code."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .data import DataError, read_json
from .upstream import DEFAULT_SOURCE, ROOT


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def database_summary(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        integrity = [row[0] for row in conn.execute('PRAGMA integrity_check')]
        tables = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        counts = {name: conn.execute('SELECT COUNT(*) FROM "' + name.replace('"', '""') + '"').fetchone()[0]
                  for name in tables}
    if integrity != ['ok']:
        raise DataError(f'Database integrity check failed: {path}')
    return {'integrity_check': 'ok', 'table_rows': counts}


def capture(output):
    output = Path(output).resolve()
    # Refuse reuse, including an empty directory: checkpoints are append-only.
    output.mkdir(parents=True, exist_ok=False)
    records = []

    def copy(path, database=False):
        relative = path.relative_to(ROOT)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if database and path.name != 'cet-practice-release.db':
            # SQLite backup reads a consistent snapshot, including committed WAL pages.
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as source:
                with closing(sqlite3.connect(target)) as destination:
                    source.backup(destination)
            extra = {'method': 'sqlite_online_backup', **database_summary(target)}
        else:
            original_hash = digest(path)
            shutil.copyfile(path, target)
            if digest(target) != original_hash or digest(path) != original_hash:
                raise DataError(f'Source changed during capture: {relative}')
            extra = {'method': 'byte_copy', 'source_sha256': original_hash}
            if database:
                extra.update(database_summary(target))
        records.append({'path': relative.as_posix(), 'bytes': target.stat().st_size,
                        'sha256': digest(target), **extra})

    for directory in ('cet_reading', 'tests', 'annotations', 'integration', 'data/demo'):
        for path in sorted((ROOT / directory).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                copy(path)
    for name in ('README.md', 'requirements-ml.lock.txt', 'Start-reading-agent.cmd',
                 'THIRD_PARTY_NOTICES.md', '.gitignore'):
        copy(ROOT / name)
    for path in sorted((ROOT / 'artifacts/models').rglob('*')):
        if path.is_file():
            copy(path)
    for directory in sorted((ROOT / 'artifacts').iterdir()):
        if directory.is_dir() and (directory / 'metrics.json').is_file():
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    copy(path)
    for path in sorted((ROOT / 'data/private').glob('*.db')):
        copy(path, database=True)
    # Pin the exact original paragraph segmentation and the integrated frontend.
    for directory in ('frontend/src', 'frontend/dist'):
        for path in sorted((DEFAULT_SOURCE / directory).rglob('*')):
            if path.is_file():
                copy(path)
    for name in ('frontend/package.json', 'frontend/package-lock.json',
                 'backend/requirements-runtime.txt'):
        copy(DEFAULT_SOURCE / name)
    for name in ('artifacts/cet-practice-v1.5.0-SHA256SUMS.txt',
                 'artifacts/cet-practice-2e6c3234.zip',
                 'artifacts/CET-Practice-v1.5.0-Windows-x64-NoAudio.zip'):
        path = ROOT / name
        if path.is_file():
            copy(path)
    environment = {
        'python': platform.python_version(), 'executable': sys.executable,
        'platform': platform.platform(),
        'packages': sorted({f'{d.metadata["Name"]}=={d.version}'
                            for d in importlib.metadata.distributions() if d.metadata['Name']}),
    }
    write_json(output / 'environment.json', environment)
    records.append({'path': 'environment.json', 'sha256': digest(output / 'environment.json'),
                    'bytes': (output / 'environment.json').stat().st_size, 'method': 'generated'})
    manifest = {
        'schema_version': 1, 'checkpoint_id': output.name,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Preserve baseline; historical 80-question splits are development-only for future optimization.',
        'baseline_results': 'artifacts/cet4-ai-reviewed-final',
        'annotation_provenance': 'ai_simulated_review',
        'baseline_configuration': {
            'features': ['stem', 'options.A', 'options.B', 'options.C', 'options.D'],
            'tfidf': {'ngram_range': [1, 2], 'sublinear_tf': True, 'min_df': 1, 'max_df': 1.0},
            'logistic_regression': {'C': 1, 'max_iter': 2000, 'class_weight': 'balanced', 'random_state': 42},
            'confirmation': {'minimum_top_probability': 0.60, 'minimum_top_two_gap': 0.15},
            'recommendation': {'hard_skill_filter': True, 'skill_weight': 0.7,
                               'similarity_weight': 0.3, 'maximum_items': 3},
        },
        'files': records,
    }
    write_json(output / 'checkpoint_manifest.json', manifest)
    (output / 'checkpoint_manifest.sha256').write_text(
        digest(output / 'checkpoint_manifest.json') + '\n', encoding='ascii')
    return {'checkpoint': str(output), 'files': len(records),
            'databases': sum('table_rows' in row for row in records), 'verified': verify(output)}


def verify(directory):
    directory = Path(directory)
    if digest(directory / 'checkpoint_manifest.json') != (directory / 'checkpoint_manifest.sha256').read_text().strip():
        raise DataError('Checkpoint manifest checksum mismatch')
    manifest = read_json(directory / 'checkpoint_manifest.json')
    for row in manifest['files']:
        path = (directory / row['path']).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != row['sha256']:
            raise DataError(f'Checkpoint checksum mismatch: {row["path"]}')
    return True


def differences(a, b, path=''):
    """Compare all outputs, allowing only tiny floating point roundoff."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [item for key in a for item in differences(a[key], b[key], path + '/' + key)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [item for i, (x, y) in enumerate(zip(a, b)) for item in differences(x, y, f'{path}/{i}')]
    if type(a) in (int, float) and type(b) in (int, float):
        return [] if math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) else [path]
    return [] if a == b else [path]


def reproduce(directory, output=None):
    directory = Path(directory).resolve()
    verify(directory)
    output = Path(output).resolve() if output is not None else directory / 'reproduction'
    report_path = output.with_name(output.name + '_report.json')
    if output.exists() or report_path.exists():
        raise DataError('Reproduction already recorded. Choose a new --output directory.')
    command = [sys.executable, '-X', 'utf8', '-m', 'cet_reading.real_experiment',
               '--labels', 'annotations/cet4_experiment/simulated_review/labels_ai_simulated.json',
               '--reviewed-pairs', 'annotations/cet4_experiment/simulated_review/pairs_revised105_ai.json',
               '--output', str(output)]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, encoding='utf-8')
    report = {'command': command, 'cwd': str(directory), 'returncode': result.returncode,
              'stdout': result.stdout, 'stderr': result.stderr, 'files': {}}
    if result.returncode == 0:
        original = directory / 'artifacts/cet4-ai-reviewed-final'
        for path in sorted(original.glob('*.json')):
            delta = differences(read_json(path), read_json(output / path.name))
            report['files'][path.name] = {'matches': not delta, 'differences': delta}
    report['passed'] = result.returncode == 0 and bool(report['files']) and all(
        row['matches'] for row in report['files'].values())
    write_json(report_path, report)
    if not report['passed']:
        raise DataError(f'Reproduction failed; inspect {report_path}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('capture', 'verify', 'reproduce'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, help='New reproduction output directory')
    args = parser.parse_args()
    try:
        if args.output is not None and args.action != 'reproduce':
            parser.error('--output is only valid with reproduce')
        result = reproduce(args.directory, args.output) if args.action == 'reproduce' else {
            'capture': capture, 'verify': verify,
        }[args.action](args.directory)
    except (DataError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
