"""Freeze article-group holdouts and reject their use in development partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .data import DataError, read_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / 'annotations/evaluation/final_test_v2.json'
SEED = 'english-reading-final-holdout-v1-20261121'
NEAR_DUPLICATE_THRESHOLD = 0.75


def sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def body(passage):
    return ' '.join(re.findall(r'\w+', ' '.join(p['text'] for p in passage['paragraphs']).casefold()))


def shingles(passage):
    words = body(passage).split()
    return set(zip(words, words[1:], words[2:]))


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def paper(identifier):
    return identifier.split(':')[0]


def historical_exposure(checkpoint):
    """Use archived annotations/results, never candidate labels or model scores."""
    checkpoint = Path(checkpoint)
    directories = [checkpoint / 'annotations/cet4_experiment']
    directories.extend(p for p in (checkpoint / 'artifacts').iterdir()
                       if p.is_dir() and (p / 'metrics.json').exists())
    ids = set()
    sources = []
    pattern = r'cet4-\d{4}-\d{2}-\d+:reading[12]:[\w-]+'
    for directory in directories:
        for path in sorted(directory.rglob('*.json')):
            found = set(re.findall(pattern, path.read_text(encoding='utf-8-sig')))
            if found:
                ids.update(found)
                with path.open('rb') as stream:
                    file_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                sources.append({'path': path.relative_to(checkpoint).as_posix(), 'sha256': file_digest})
    # Conservatively reserve no article from a paper opened in recorded practice,
    # even when that session has no submitted answers or only visited listening.
    for path in sorted((checkpoint / 'data/private').glob('*.db')):
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {'sessions', 'papers'} <= tables:
                continue
            keys = [row[0] for row in conn.execute(
                'SELECT DISTINCT p.paper_key FROM sessions s JOIN papers p ON p.id=s.paper_id')]
        cet4_keys = [key for key in keys if re.fullmatch(r'cet4-\d{4}-\d{2}-\d+', key)]
        if cet4_keys:
            ids.update(key + ':reading1:recorded-practice' for key in cet4_keys)
            with path.open('rb') as stream:
                file_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            sources.append({'path': path.relative_to(checkpoint).as_posix(),
                            'sha256': file_digest, 'recorded_practice_papers': sorted(cet4_keys)})
    return ids, sources


def freeze(checkpoint, output=DEFAULT_MANIFEST, count=20):
    from .checkpoint import digest, verify, write_json
    from .upstream import read_catalog, COMMIT

    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise DataError('Frozen manifest already exists; do not overwrite it.')
    verify(checkpoint)
    bank = checkpoint / 'data/private/cet-practice-release.db'
    offsets = checkpoint / f'artifacts/upstream/cet-practice-{COMMIT}/frontend/src/readingParagraphs.json'

    def connect():
        conn = sqlite3.connect(bank.as_uri() + '?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    passages, questions = read_catalog(SimpleNamespace(connect=connect), read_json(offsets))
    by_id = {p['passage_id']: p for p in passages}
    by_passage = defaultdict(list)
    for q in questions:
        by_passage[q['passage_id']].append(q)
    exposure, sources = historical_exposure(checkpoint)
    exposed_papers = {paper(key) for key in exposure}
    development = [p for p in passages if paper(p['passage_id']) in exposed_papers]
    terms = {p['passage_id']: shingles(p) for p in passages}
    excluded = []
    eligible = []
    for p in sorted(passages, key=lambda p: p['passage_id']):
        key = p['passage_id']
        rows = by_passage[key]
        reason = None
        if paper(key) in exposed_papers:
            reason = 'historically_exposed_paper'
        elif len(rows) != 5 or len(p['paragraphs']) < 3 or any(
                q['status'] != 'reviewed' or q['reference_answer'] not in q['options'] for q in rows):
            reason = 'incomplete_source_record'
        elif any(body(p) == body(d) or similarity(terms[key], terms[d['passage_id']])
                 >= NEAR_DUPLICATE_THRESHOLD for d in development):
            reason = 'duplicate_or_near_duplicate_of_development'
        if reason:
            excluded.append({'passage_id': key, 'reason': reason})
        else:
            eligible.append(p)
    selected = []
    years, sections = Counter(), Counter()
    while len(selected) < count:
        if not eligible:
            raise DataError(f'Not enough independent articles for {count} holdout passages')
        def priority(p):
            key = p['passage_id']
            year, section = paper(key).split('-')[1], key.split(':')[1]
            return (years[year], sections[(year, section)], sha(SEED + '\n' + key))
        chosen = min(eligible, key=priority)
        selected.append(chosen)
        key = chosen['passage_id']
        year, section = paper(key).split('-')[1], key.split(':')[1]
        years[year] += 1
        sections[(year, section)] += 1
        # One final-test article per paper; quarantine the companion article.
        eligible = [p for p in eligible if paper(p['passage_id']) != paper(key)
                    and similarity(terms[key], terms[p['passage_id']]) < NEAR_DUPLICATE_THRESHOLD]
    selected_ids = {p['passage_id'] for p in selected}
    reserved_papers = {paper(key) for key in selected_ids}
    # Reserve near duplicates anywhere in this catalog, not just the chosen IDs.
    quarantine = [p for p in passages if paper(p['passage_id']) in reserved_papers or any(
        similarity(terms[p['passage_id']], terms[key]) >= NEAR_DUPLICATE_THRESHOLD for key in selected_ids)]
    audit_targets = [p for p in passages if p not in quarantine]
    comparisons = [(similarity(terms[s['passage_id']], terms[d['passage_id']]),
                    s['passage_id'], d['passage_id']) for s in selected for d in audit_targets]
    maximum = max(comparisons, default=(0, None, None))
    if maximum[0] >= NEAR_DUPLICATE_THRESHOLD or reserved_papers & exposed_papers:
        raise DataError('Cross-partition leakage found')

    def record(p):
        key = p['passage_id']
        rows = sorted(by_passage[key], key=lambda q: q['question_id'])
        return {
            'passage_id': key, 'paper_key': paper(key),
            'normalized_body_sha256': sha(body(p)),
            'question_ids': [q['question_id'] for q in rows],
            'questions_sha256': sha(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
        }

    manifest = {
        'schema_version': 1, 'holdout_id': output.stem,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'frozen_unlabeled_not_evaluated', 'exam_scope': ['cet4'],
        'historical_exposure_scope': 'Archived experiment annotations/result IDs and papers opened in recorded practice; ordinary bank availability is not evidence of prior experimental use.',
        'limitations': ['Not an independent external dataset.',
                       'No claim that source text has never been viewed; exclusion is based on recorded experiment use.',
                       'Skill/evidence annotations pending; class coverage is unknown.',
                       'Word-trigram duplicate screening is lexical, not an exhaustive semantic audit.'],
        'selection': {'seed': SEED, 'passage_count': count,
                      'method': 'Greedy least-represented year, then year/section, SHA-256 tie-break; no labels or scores.',
                      'one_passage_per_paper': True, 'near_duplicate_jaccard_threshold': NEAR_DUPLICATE_THRESHOLD},
        'source': {'bank_sha256': digest(bank), 'offsets_sha256': digest(offsets),
                   'checkpoint_manifest_sha256': digest(checkpoint / 'checkpoint_manifest.json')},
        'historical_development': {
            'original_splits': read_json(checkpoint / 'annotations/cet4_experiment/passage_splits.json'),
            'policy': 'All historical train/validation/test articles are development-only in subsequent optimization.',
            'exposed_identifiers': sorted(exposure), 'exposed_papers': sorted(exposed_papers),
            'evidence_files': sources,
        },
        'passages': [record(p) for p in sorted(selected, key=lambda p: p['passage_id'])],
        'reserved_paper_keys': sorted(reserved_papers),
        'quarantined_passages': [record(p) for p in sorted(quarantine, key=lambda p: p['passage_id'])],
        'audit': {'catalog_passages': len(passages), 'catalog_questions': len(questions),
                  'test_passages': len(selected),
                  'test_questions': sum(len(by_passage[p['passage_id']]) for p in selected),
                  'quarantined_passages': len(quarantine),
                  'remaining_development_passages': len(audit_targets),
                  'year_counts': dict(sorted(years.items())),
                  'section_counts': dict(Counter(p['passage_id'].split(':')[1] for p in selected)),
                  'cross_partition_exact_duplicate_count': 0,
                  'cross_partition_near_duplicate_count': 0,
                  'max_cross_partition_trigram_jaccard': maximum[0],
                  'maximum_pair': list(maximum[1:]), 'excluded': excluded},
        'protocol': {
            'development_forbidden': ['train', 'validation', 'threshold_selection', 'ranking_weight_selection', 'feature_selection'],
            'annotation': 'Create separate labels without model predictions; record actual provenance; keep IDs fixed.',
            'final_evaluation': 'Freeze model/configuration hashes before evaluating; record results once, including failures.',
            'changes_after_test': 'Any tuning after reading final results makes this holdout development data; reserve a new version.',
        },
    }
    write_json(output, manifest)
    output.with_suffix('.sha256').write_text(digest(output) + '\n', encoding='ascii')
    return manifest['audit']


def load_manifest(path=DEFAULT_MANIFEST):
    from .checkpoint import digest
    path = Path(path)
    if digest(path) != path.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise DataError('Frozen holdout manifest checksum mismatch')
    return read_json(path)


def assert_development_safe(dataset, manifest_path=DEFAULT_MANIFEST, forbid_test=False):
    path = Path(manifest_path)
    if not path.exists():
        if path.with_suffix('.sha256').exists():
            raise DataError('Frozen holdout manifest is missing')
        return
    manifest = load_manifest(path)
    reserved = list(manifest['quarantined_passages'])
    papers = set(manifest['reserved_paper_keys'])
    prospective = ROOT / 'annotations/evaluation/prospective_v1.json'
    if path.resolve() == DEFAULT_MANIFEST.resolve() and (prospective.exists() or prospective.with_suffix('.sha256').exists()):
        additional = load_manifest(prospective)
        reserved.extend(additional['quarantined_passages'])
        papers.update(additional['reserved_paper_keys'])
    ids = {row['passage_id'] for row in reserved}
    hashes = {row['normalized_body_sha256'] for row in reserved}
    for p in dataset['passages']:
        if p['split'] not in ('train', 'validation') and not (forbid_test and p['split'] == 'test'):
            continue
        if (p['passage_id'] in ids or paper(p['passage_id']) in papers or sha(body(p)) in hashes
                or p.get('duplicate_group_id') in hashes):
            raise DataError(f'Frozen final-test article cannot be used for development or routine test runs: {p["passage_id"]}')


def audit_catalog(manifest_path=DEFAULT_MANIFEST, bank=None, offsets=None):
    """Recompute leakage checks against the actual catalog without predicting labels."""
    from .checkpoint import digest
    from .real_data import BANK, OFFSETS
    from .upstream import read_catalog
    manifest = load_manifest(manifest_path)
    bank, offsets = Path(bank or BANK), Path(offsets or OFFSETS)
    if digest(bank) != manifest['source']['bank_sha256'] or digest(offsets) != manifest['source']['offsets_sha256']:
        raise DataError('Catalog input hash differs from the frozen holdout source')

    def connect():
        conn = sqlite3.connect(bank.resolve().as_uri() + '?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    passages, questions = read_catalog(SimpleNamespace(connect=connect), read_json(offsets))
    by_id = {p['passage_id']: p for p in passages}
    by_passage = defaultdict(list)
    for q in questions:
        by_passage[q['passage_id']].append(q)
    for row in manifest['quarantined_passages'] + manifest['passages']:
        p = by_id[row['passage_id']]
        rows = sorted(by_passage[row['passage_id']], key=lambda q: q['question_id'])
        if (sha(body(p)) != row['normalized_body_sha256']
                or sha(json.dumps(rows, ensure_ascii=False, sort_keys=True)) != row['questions_sha256']
                or [q['question_id'] for q in rows] != row['question_ids']):
            raise DataError(f'Frozen article content changed: {row["passage_id"]}')
    test_ids = {p['passage_id'] for p in manifest['passages']}
    quarantined_ids = {p['passage_id'] for p in manifest['quarantined_passages']}
    test_papers = {paper(key) for key in test_ids}
    exposed_papers = set(manifest['historical_development']['exposed_papers'])
    if len(test_ids) != manifest['selection']['passage_count'] or len(test_papers) != len(test_ids):
        raise DataError('Duplicate final-test article or paper')
    if test_papers & exposed_papers or not test_ids <= quarantined_ids:
        raise DataError('Final-test overlap with historical development')
    terms = {p['passage_id']: shingles(p) for p in passages}
    development = [p for p in passages if p['passage_id'] not in quarantined_ids]
    for p in passages:
        key = p['passage_id']
        should_reserve = paper(key) in test_papers or any(
            similarity(terms[key], terms[t]) >= NEAR_DUPLICATE_THRESHOLD for t in test_ids)
        if should_reserve != (key in quarantined_ids):
            raise DataError(f'Quarantine coverage differs: {key}')
    cross = [similarity(terms[t], terms[d['passage_id']]) for t in test_ids for d in development]
    maximum = max(cross, default=0)
    if maximum >= NEAR_DUPLICATE_THRESHOLD:
        raise DataError('Cross-partition near duplicate found')
    intra = [similarity(terms[a], terms[b]) for a in test_ids for b in test_ids if a < b]
    if max(intra, default=0) >= NEAR_DUPLICATE_THRESHOLD:
        raise DataError('Duplicate articles within final test')
    historical_splits = manifest['historical_development']['original_splits']
    original_roles = {key: split for split, keys in historical_splits.items() for key in keys}
    pool = [{
        'passage_id': p['passage_id'], 'role': 'development',
        'historical_split': original_roles.get(p['passage_id']),
        'question_ids': sorted(q['question_id'] for q in by_passage[p['passage_id']]),
        'normalized_body_sha256': sha(body(p)),
    } for p in sorted(development, key=lambda p: p['passage_id'])]
    return {
        'holdout_id': manifest['holdout_id'], 'checksum_verified': True,
        'source_hashes_verified': True, 'content_fingerprints_verified': True,
        'test_passages': len(test_ids),
        'test_questions': sum(len(by_passage[key]) for key in test_ids),
        'quarantined_passages': len(quarantined_ids),
        'development_passages': len(pool),
        'cross_partition_exact_duplicate_count': sum(body(by_id[t]) == body(d)
                                                   for t in test_ids for d in development),
        'cross_partition_near_duplicate_count': sum(x >= NEAR_DUPLICATE_THRESHOLD for x in cross),
        'max_cross_partition_trigram_jaccard': maximum,
        'max_test_internal_trigram_jaccard': max(intra, default=0),
        'development_pool': pool,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    try:
        if args.verify:
            result = audit_catalog(args.output)
            result.pop('development_pool')
        else:
            if args.checkpoint is None or args.count < 1:
                parser.error('Provide --checkpoint and a positive --count')
            result = freeze(args.checkpoint, args.output, args.count)
    except (DataError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
