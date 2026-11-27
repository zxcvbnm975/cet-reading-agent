"""Reserve new unlabeled CET-4 articles without scoring or reading old holdout labels."""
import argparse
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from .checkpoint import digest, write_json
from .data import DataError, read_json, validate
from .holdout import ROOT, body, load_manifest, paper, sha, shingles, similarity
from .review_packets import write_packet
from .human_review import reviewed_labels

MANIFEST = ROOT / 'annotations/evaluation/prospective_v1.json'


def select_passages(passages, questions, used_passages, excluded_papers, count):
    grouped = defaultdict(list)
    for q in questions:
        grouped[q['passage_id']].append(q)
    used_terms = [shingles(p) for p in used_passages]
    terms = {p['passage_id']: shingles(p) for p in passages}
    parents = {p['passage_id']: p['passage_id'] for p in passages}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for i, left in enumerate(passages):
        for right in passages[i + 1:]:
            a, b = left['passage_id'], right['passage_id']
            if paper(a) == paper(b) or similarity(terms[a], terms[b]) >= .75:
                parents[find(a)] = find(b)
    components = defaultdict(list)
    for p in passages:
        components[find(p['passage_id'])].append(p)
    selected = []
    for p in sorted(passages, key=lambda p: sha('prospective-v1:' + p['passage_id'])):
        qs = grouped[p['passage_id']]
        if paper(p['passage_id']) in excluded_papers or len(qs) != 5:
            continue
        if any(q['status'] != 'reviewed' or q['reference_answer'] not in q['options'] for q in qs):
            continue
        component = components[find(p['passage_id'])]
        if any(paper(item['passage_id']) in excluded_papers for item in component):
            continue
        if any(similarity(terms[item['passage_id']], old) >= .75 for item in component for old in used_terms):
            continue
        selected.append(p)
        excluded_papers.update(paper(item['passage_id']) for item in component)
        used_terms.extend(terms[item['passage_id']] for item in component)
        if len(selected) == count:
            break
    return selected


def reserve(dataset_path, output, count=10):
    from .real_data import BANK, OFFSETS
    from .upstream import read_catalog
    if count <= 0 or type(count) is not int:
        raise DataError('Passage count must be a positive integer')
    if MANIFEST.exists() or Path(output).exists():
        raise DataError('Prospective manifest or packet already exists; preserve this reservation')
    dataset = read_json(dataset_path)
    validate(dataset)

    def connect():
        conn = sqlite3.connect(BANK.resolve().as_uri() + '?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    passages, questions = read_catalog(SimpleNamespace(connect=connect), read_json(OFFSETS))
    old = load_manifest()
    excluded = {paper(p['passage_id']) for p in dataset['passages']} | set(old['reserved_paper_keys'])
    exposure = {}
    for name in ('reading-agent.db', 'reading-agent-demo.db'):
        path = ROOT / 'data/private' / name
        if not path.exists():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            keys = sorted(r[0] for r in conn.execute('SELECT DISTINCT p.paper_key FROM sessions s JOIN papers p ON p.id=s.paper_id'))
        exposure[name] = keys
        excluded.update(keys)
    used = dataset['passages'] + [p for p in passages if p['passage_id'] in {r['passage_id'] for r in old['quarantined_passages']}]
    initial_excluded = sorted(excluded)
    selected = select_passages(passages, questions, used, set(excluded), count)
    if not selected:
        raise DataError('No unexposed eligible articles remain; obtain new independent material')
    by_id = {p['passage_id']: p for p in passages}
    test_ids = {p['passage_id'] for p in selected}
    test_papers = {paper(key) for key in test_ids}
    terms = [shingles(p) for p in selected]
    quarantine_ids = set(test_ids)
    while True:
        previous = set(quarantine_ids)
        related_papers = {paper(key) for key in quarantine_ids}
        related_terms = [shingles(by_id[key]) for key in quarantine_ids]
        quarantine_ids.update(p['passage_id'] for p in passages if paper(p['passage_id']) in related_papers
                              or any(similarity(shingles(p), t) >= .75 for t in related_terms))
        if previous == quarantine_ids:
            break
    quarantine = [p for p in passages if p['passage_id'] in quarantine_ids]
    if {paper(p['passage_id']) for p in quarantine} & set(initial_excluded):
        raise DataError('Prospective companion/duplicate closure overlaps recorded development exposure')
    qindex = defaultdict(list)
    for q in questions:
        qindex[q['passage_id']].append(q)

    def record(p):
        return {'passage_id': p['passage_id'], 'normalized_body_sha256': sha(body(p)),
                'question_ids': sorted(q['question_id'] for q in qindex[p['passage_id']])}

    manifest = {'schema_version': 1, 'role': 'prospective_unlabeled_not_evaluated',
                'requested_passages': count, 'actual_passages': len(selected), 'passages': [record(p) for p in selected],
                'quarantined_passages': [record(p) for p in quarantine],
                'reserved_paper_keys': sorted({paper(p['passage_id']) for p in quarantine}),
                'excluded_papers': initial_excluded, 'recorded_practice_exposure': exposure,
                'source_sha256': {'bank': digest(BANK), 'offsets': digest(OFFSETS), 'development': digest(dataset_path)},
                'selection': 'One article per paper, fixed SHA-256 order, no skill labels or model scores.',
                'exposure_audit': 'Recorded development and local sessions excluded; humans must disclose additional prior exposure.',
                'independent_human_review_completed': False, 'predictions_generated': False}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    selected_questions = [q for q in questions if q['passage_id'] in test_ids]
    write_packet(output, [by_id[key] for key in sorted(test_ids)], selected_questions)
    blank = read_json(output / 'labels.blank.json')
    blank.update(provenance='human_reviewed', human_review_completed=False, prior_exposure_checked=False)
    for row in blank['labels']:
        row['primary_operation'] = None
    write_json(output / 'labels.blank.json', blank)
    write_json(output / 'reviewer-1.blank.json', blank)
    write_json(output / 'reviewer-2.blank.json', blank)
    write_json(MANIFEST, manifest)
    MANIFEST.with_suffix('.sha256').write_text(digest(MANIFEST) + '\n', encoding='ascii')
    write_json(output / 'reservation.json', {'manifest': MANIFEST.relative_to(ROOT).as_posix(), 'sha256': digest(MANIFEST),
                                           'questions': len(selected_questions), 'human_review': 'pending'})
    return {'passages': len(selected), 'questions': len(selected_questions), 'predictions_generated': False}


def freeze(output):
    from .model_bundle import SOURCE_FILES
    from .release import current
    manifest = load_manifest(MANIFEST)
    release = current()
    pointer = read_json(ROOT / 'annotations/releases/current.json')
    output = Path(output)
    if output.exists():
        raise DataError('Use a new prospective freeze path')
    write_json(output, {'role': 'new_prospective_pre_evaluation_freeze',
               'release_manifest': pointer['manifest'], 'release_sha256': pointer['sha256'],
               'prospective_sha256': digest(MANIFEST), 'model_version': release['model_version'],
               'evaluation_source_sha256': {n: digest(ROOT / 'cet_reading' / n) for n in
                                            (*SOURCE_FILES, 'prospective.py', 'final_evaluation.py', 'human_review.py')},
               'passage_ids': [p['passage_id'] for p in manifest['passages']],
               'labels_read': False, 'predictions_generated': False})
    output.with_suffix('.sha256').write_text(digest(output) + '\n', encoding='ascii')
    return {'freeze': str(output), 'predictions_generated': False}


def evaluate(frozen, labels_path, output):
    from .final_evaluation import evaluate_labeled
    from .model_bundle import load_bundle
    from .optimization import write_pair_packet
    from .release import inside, verify
    from .real_data import BANK, OFFSETS
    from .upstream import read_catalog
    frozen, output = Path(frozen), Path(output)
    if output.exists():
        raise DataError('Preserve previous results; use a new output directory')
    if digest(frozen) != frozen.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise DataError('Prospective freeze checksum mismatch')
    binding = read_json(frozen)
    manifest = load_manifest(MANIFEST)
    if digest(MANIFEST) != binding['prospective_sha256']:
        raise DataError('Prospective reservation changed')
    for name, expected in binding['evaluation_source_sha256'].items():
        if digest(ROOT / 'cet_reading' / name) != expected:
            raise DataError('Evaluation source changed after freezing: ' + name)
    release_path = inside(ROOT, binding['release_manifest'])
    if digest(release_path) != binding['release_sha256']:
        raise DataError('Frozen release changed')
    release = verify(release_path)
    if digest(BANK) != manifest['source_sha256']['bank'] or digest(OFFSETS) != manifest['source_sha256']['offsets']:
        raise DataError('Prospective source bank or offsets changed')

    def connect():
        conn = sqlite3.connect(BANK.resolve().as_uri() + '?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    passages, questions = read_catalog(SimpleNamespace(connect=connect), read_json(OFFSETS))
    ids = set(binding['passage_ids'])
    passages = [p for p in passages if p['passage_id'] in ids]
    questions = [q for q in questions if q['passage_id'] in ids]
    review = read_json(labels_path)
    if review.get('prior_exposure_checked') is not True:
        raise DataError('Confirm and disclose prior exposure before interpreting this as independent evaluation')
    reviewed_labels(review, {'passages': passages, 'questions': questions})
    dataset = read_json(inside(ROOT, release['dataset']))
    bundle, info = load_bundle(dataset, inside(ROOT, release['model_dir']))
    report, predictions, recs, pool, study = evaluate_labeled(dataset, bundle, passages, questions, review)
    output.mkdir(parents=True, exist_ok=False)
    report.update(provenance='human_reviewed', human_review_completed=True, reviewer=review['reviewer'],
                  scope='new_prospective_articles_after_recorded_exposure_exclusion',
                  model_version=info['version'], labels_sha256=digest(labels_path), freeze_sha256=digest(frozen),
                  correct_confirmation_simulated=True, actual_user_confirmation_evaluated=False,
                  strict_recommendation_human_review='pending',
                  pairs_to_review=write_pair_packet(output / 'blind-review', study, recs))
    write_json(output / 'metrics.json', report)
    write_json(output / 'predictions.json', predictions)
    write_json(output / 'recommendations.json', recs)
    write_json(output / 'candidate-pool.json', pool)
    return {'usable': report['usable'], 'classification_macro_f1': report['classification']['macro_f1']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='reserve', choices=('reserve', 'freeze', 'evaluate'))
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/private/development_v2/dataset_v2.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--labels', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'reserve':
            print(reserve(args.dataset, args.output, args.count))
        elif args.action == 'freeze':
            print(freeze(args.output))
        else:
            if args.freeze is None or args.labels is None:
                raise DataError('Provide --freeze and --labels')
            print(evaluate(args.freeze, args.labels, args.output))
    except (DataError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
