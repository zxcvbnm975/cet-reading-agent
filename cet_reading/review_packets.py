"""Prepare local-only annotation materials and validate completed judgments."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from .checkpoint import digest, write_json
from .data import DataError, SKILLS, read_json, validate
from .holdout import (DEFAULT_MANIFEST, assert_development_safe, audit_catalog,
                      load_manifest, paper, shingles, similarity)


def index(rows, field):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise DataError(f'Duplicate {field} in review data')
    return result


def write_packet(output, passages, questions):
    """Use one copy of each passage; present no skill labels or model output."""
    ids = {q['passage_id'] for q in questions}
    packet = {'passages': [{k: p[k] for k in ('passage_id', 'title', 'paragraphs')}
                           for p in passages if p['passage_id'] in ids],
              'questions': [{k: q[k] for k in ('question_id', 'passage_id', 'stem', 'options', 'reference_answer')}
                            for q in questions]}
    write_json(output / 'materials.json', packet)
    lines = ['# 独立标注材料', '', '先独立阅读原文与题目，再填写 labels.blank.json 的副本。']
    for p in packet['passages']:
        lines.extend(['', '## ' + p['passage_id'], ''])
        lines.extend(f"{para['paragraph_id']} {para['text']}\n" for para in p['paragraphs'])
        for q in packet['questions']:
            if q['passage_id'] != p['passage_id']:
                continue
            lines.extend(['', '### ' + q['question_id'], '', q['stem'], ''])
            lines.extend(f'{key}. {value}' for key, value in q['options'].items())
            lines.extend(['', '参考答案 ' + str(q['reference_answer'])])
    (output / 'materials.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(output / 'labels.blank.json', {'reviewer': '', 'provenance': 'human_reviewed',
        'human_review_completed': False, 'labels': [
        {'question_id': q['question_id'], 'usable': None, 'primary_skill': None,
         'evidence_type': None, 'evidence_paragraph_ids': [], 'note': ''}
        for q in questions]})


def validate_labels(payload, passages, questions, *, complete):
    if not isinstance(payload, dict) or not str(payload.get('reviewer') or '').strip():
        raise DataError('Provide the actual human reviewer name or identifier')
    if not isinstance(payload.get('labels'), list) or not payload['labels']:
        raise DataError('No labels supplied')
    rows = index(payload['labels'], 'question_id')
    qindex = index(questions, 'question_id')
    pindex = index(passages, 'passage_id')
    if not rows.keys() <= qindex.keys() or (complete and rows.keys() != qindex.keys()):
        raise DataError('Review IDs differ from the expected questions')
    for key, row in rows.items():
        q = qindex[key]
        valid_ids = {p['paragraph_id'] for p in pindex[q['passage_id']]['paragraphs']}
        usable, evidence = row.get('usable'), row.get('evidence_paragraph_ids')
        if (type(usable) is not bool or not isinstance(evidence, list)
                or not all(isinstance(pid, str) for pid in evidence)
                or len(evidence) != len(set(evidence)) or not set(evidence) <= valid_ids):
            raise DataError(f'{key}: invalid usability or paragraph IDs')
        if not usable:
            if not str(row.get('note') or '').strip() or row.get('primary_skill') or row.get('evidence_type') or evidence:
                raise DataError(f'{key}: document the exclusion without assigning labels')
        elif (q['reference_answer'] not in q['options'] or row.get('primary_skill') not in SKILLS
              or row.get('evidence_type') not in ('local', 'global', 'unavailable')
              or (row['evidence_type'] == 'local') != bool(evidence)):
            raise DataError(f'{key}: incomplete usable label')
    return rows


def development(dataset_path, output):
    dataset = read_json(dataset_path)
    report = validate(dataset)
    assert_development_safe(dataset, forbid_test=True)
    passages, questions = dataset['passages'], dataset['questions']
    cross = [similarity(shingles(a), shingles(b)) for a, b in combinations(passages, 2)
             if a['split'] != b['split']]
    if max(cross, default=0) >= .75 or any(
        (a['exam_type'], a.get('source_paper_key') or paper(a['passage_id'])) ==
        (b['exam_type'], b.get('source_paper_key') or paper(b['passage_id'])) and a['split'] != b['split']
        for a, b in combinations(passages, 2)
    ):
        raise DataError('Found a cross-partition same-paper or near-duplicate passage')
    output.mkdir(parents=True, exist_ok=False)
    write_packet(output, passages, questions)
    queue = read_json(Path('annotations/development_v2/review_queue.json'))
    write_json(output / 'adjudication.json', {'priority_queue': queue, 'provisional': dataset['annotations']})
    report.update(max_cross_partition_trigram_jaccard=max(cross, default=0),
                  question_status=dict(Counter(q['status'] for q in questions)),
                  annotation_provenance=dict(Counter(a['provenance'] for a in dataset['annotations'])),
                  independent_human_reviewed=sum(bool(a.get('independent_human_review')) for a in dataset['annotations']),
                  holdout_sha256=digest(DEFAULT_MANIFEST))
    write_json(output / 'audit.json', report)
    return report


def holdout_materials():
    from .real_data import BANK, OFFSETS
    from .upstream import read_catalog
    from .corpus import connect_bank
    from types import SimpleNamespace

    manifest = load_manifest()
    audit_catalog()
    passages, questions = read_catalog(SimpleNamespace(connect=lambda: connect_bank(BANK)), read_json(OFFSETS))
    passages, questions = index(passages, 'passage_id'), index(questions, 'question_id')
    return ([passages[p['passage_id']] for p in manifest['passages']],
            [questions[q] for p in manifest['passages'] for q in p['question_ids']])


def merge_development(dataset_path, review_path, output):
    dataset = read_json(dataset_path)
    review = read_json(review_path)
    from .human_review import require_human, reviewed_labels
    require_human(review)
    labels = validate_labels(review, dataset['passages'], dataset['questions'], complete=False)
    if any('primary_operation' in row for row in review['labels']):
        reviewed_labels(review, dataset, complete=False)
    annotations = index(dataset['annotations'], 'question_id')
    for q in dataset['questions']:
        key = q['question_id']
        if key not in labels:
            continue
        label = labels[key]
        q['status'] = 'reviewed' if label['usable'] else 'needs_review'
        if label['usable']:
            annotations[key].update({field: label[field] for field in
                                     ('primary_skill', 'evidence_type', 'evidence_paragraph_ids')})
            annotations[key].update(provenance='human_reviewed', independent_human_review=True,
                                    reviewer=review['reviewer'], human_review_note=label.get('note', ''))
            if label.get('primary_operation') is not None:
                from .operations import NAMES
                if label['primary_operation'] not in NAMES:
                    raise DataError(f'{key}: unknown human-reviewed operation')
                annotations[key]['primary_operation'] = label['primary_operation']
        else:
            annotations[key].update(human_exclusion_reviewer=review['reviewer'],
                                    human_review_note=label['note'])
    dataset['dataset_id'] += '-reviewed-' + digest(review_path)[:10]
    dataset['annotation_provenance'] = 'mixed_provisional_and_human_review'
    assert_development_safe(dataset, forbid_test=True)
    validate(dataset)
    with output.open('x', encoding='utf-8') as target:
        import json
        json.dump(dataset, target, ensure_ascii=False, indent=2)
        target.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('development', 'holdout', 'merge-development'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, default=Path('data/private/development_v2/dataset_v2.json'))
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'development':
            development(args.dataset, args.output)
        elif args.action == 'holdout':
            passages, questions = holdout_materials()
            args.output.mkdir(parents=True, exist_ok=False)
            write_packet(args.output, passages, questions)
        else:
            if args.review is None:
                parser.error('merge-development requires --review')
            merge_development(args.dataset, args.review, args.output)
    except (DataError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
