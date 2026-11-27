"""Check public file list, documentation links and accidental secrets."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    '.gitignore', 'README.md', 'DELIVERY.md', 'THIRD_PARTY_NOTICES.md',
    'requirements-ml.lock.txt', 'Start-reading-agent.cmd', 'integration/AgentPanel.tsx',
    'configs/demo-policy.json', 'annotations/annotation_guide.md', 'annotations/README.md',
    'annotations/optimization/protocol.json', 'annotations/progressive_v1/protocol.json',
    'evidence/README.md', 'evidence/manifest.json', 'evidence/report-records.json',
    'tools/check_submission.py', 'tools/verify_results.py', 'tools/package_demo.py',
    'tests/test_pilot.py', 'tests/test_study.py', 'tests/test_final_evaluation.py',
    'tests/test_progressive.py', 'tests/test_feedback.py',
)


def public_files(root=ROOT):
    root = Path(root).resolve()
    paths = [root / name for name in FILES]
    paths.extend(sorted((root / 'cet_reading').glob('*.py')))
    paths.extend(sorted((root / 'data/demo').glob('*.json')))
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f'Missing or external public file: {path.relative_to(root)}')
    return paths


def run(root=ROOT):
    root = Path(root).resolve()
    paths = public_files(root)
    names = {p.relative_to(root).as_posix() for p in paths}
    issues = []
    secret = re.compile(r'(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|'
                        r'AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')
    for path in paths:
        content = path.read_text(encoding='utf-8-sig')
        name = path.relative_to(root).as_posix()
        if secret.search(content):
            issues.append(f'Possible credential in {name}')
        if path.suffix == '.py':
            ast.parse(content, filename=name)
        if path.suffix == '.json':
            json.loads(content)
        if path.suffix == '.md':
            for target in re.findall(r'\]\(([^\s)]+)\)', content):
                if '://' in target or target.startswith(('#', 'mailto:')):
                    continue
                candidate = (path.parent / target.split('#')[0]).resolve()
                if not candidate.is_relative_to(root) or not candidate.exists():
                    issues.append(f'Broken local Markdown link in {name}: {target}')
    is_full = (root / 'annotations/releases/current.json').is_file()
    if not is_full:
        for path in root.rglob('*'):
            rel = path.relative_to(root)
            if any(part in ('.git', '.venv', '__pycache__', 'node_modules') or part.startswith('run-')
                   for part in rel.parts):
                continue
            if path.is_file() and rel.as_posix() not in names:
                issues.append(f'Unexpected upload file: {rel.as_posix()}')
    policy = json.loads((root / 'configs/demo-policy.json').read_text(encoding='utf8'))
    if not policy['workflow_config']['confirmation'].get('always_confirm'):
        issues.append('Demo must require skill confirmation')
    if not policy['workflow_config']['confirmation'].get('abstain_on_rule_miss'):
        issues.append('Demo must preserve rule-miss uncertainty')
    if issues:
        raise ValueError('\n'.join(issues))
    return {'scope': 'full_local_allowlist' if is_full else 'public_upload_directory',
            'public_files': len(paths), 'bytes': sum(p.stat().st_size for p in paths),
            'relative_links': 'ok', 'python_syntax': 'ok', 'json': 'ok',
            'credential_pattern_scan': 'no matches; not a permissions or provenance audit'}


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
