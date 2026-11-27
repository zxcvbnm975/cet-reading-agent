"""Assemble an allowlisted archive and validate it from a clean extracted directory."""
import argparse
import subprocess
import sys
import hashlib
import json
import os
import zipfile
from pathlib import Path

from check_submission import public_files, run as check

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    sibling = ROOT.parent / 'GitHub上传版'
    source_root = sibling if (ROOT / 'annotations/releases/current.json').is_file() and sibling.is_dir() else ROOT
    check(source_root)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / 'cet-reading-agent-source.zip'
    sources = public_files(source_root)
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
        for source in sources:
            z.write(source, source.relative_to(source_root).as_posix())
    clean = output / 'clean'
    with zipfile.ZipFile(archive) as z:
        z.extractall(clean)
    commands = [
        ['-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        ['-m', 'cet_reading.demo', '--output', 'run-demo'],
        ['tools/verify_results.py'],
        ['tools/check_submission.py'],
    ]
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    environment['PYTHONNOUSERSITE'] = '1'
    with (output / 'clean-verification.txt').open('w', encoding='utf-8') as log:
        for args in commands:
            result = subprocess.run([sys.executable, '-B', '-X', 'utf8', *args],
                                    cwd=clean, env=environment, capture_output=True, encoding='utf-8')
            log.write(f"python {' '.join(args)}\n{result.stdout}{result.stderr}\n")
            result.check_returncode()
    summary = {'archive': archive.name, 'files': len(sources),
               'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
               'clean_tests': 'passed', 'demo': 'passed', 'report_metrics': 'passed',
               'submission_check': 'passed'}
    (output / 'verification.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    run(p.parse_args().output.resolve())
