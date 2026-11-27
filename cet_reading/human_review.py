"""Blank human-review packets, provenance checks and independent reviewer agreement."""
import argparse
from copy import deepcopy
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from .checkpoint import digest, write_json
from .data import DataError, read_json, validate
from .operations import NAMES
from .review_packets import validate_labels, write_packet


def require_human(review):
    if review.get('provenance') != 'human_reviewed' or review.get('human_review_completed') is not True:
        raise DataError('Human review is incomplete; do not substitute AI or simulated judgments')
    if not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip():
        raise DataError('Provide the actual human reviewer identifier')


def reviewed_labels(review, dataset, complete=True):
    require_human(review)
    rows = validate_labels(review, dataset['passages'], dataset['questions'], complete=complete)
    for key, row in rows.items():
        if row['usable'] and row.get('primary_operation') not in NAMES:
            raise DataError(f'{key}: provide a solving operation, or unknown with a note')
        if row['usable'] and row['primary_operation'] == 'unknown' and not str(row.get('note', '')).strip():
            raise DataError(f'{key}: explain the uncertain operation')
        if not row['usable'] and row.get('primary_operation') is not None:
            raise DataError(f'{key}: excluded questions must not receive operation labels')
    return rows


def prepare(dataset_path, output):
    dataset_path, output = Path(dataset_path), Path(output)
    dataset = read_json(dataset_path)
    validate(dataset)
    output.mkdir(parents=True, exist_ok=False)
    # Stable mixed order, independent of skill labels, model predictions and scores.
    questions = sorted(dataset['questions'], key=lambda q: __import__('hashlib').sha256(q['question_id'].encode()).hexdigest())
    write_packet(output, dataset['passages'], questions)
    blank = read_json(output / 'labels.blank.json')
    blank.update(provenance='human_reviewed', human_review_completed=False)
    for row in blank['labels']:
        row['primary_operation'] = None
    write_json(output / 'labels.blank.json', blank)
    write_json(output / 'reviewer-1.blank.json', deepcopy(blank))
    write_json(output / 'reviewer-2.blank.json', deepcopy(blank))
    write_json(output / 'packet.json', {'dataset_sha256': digest(dataset_path), 'questions': len(questions),
               'human_review_completed': False, 'suggested_labels_present': False,
               'operation_choices': NAMES,
               'instructions': ['Read the passage and question before inspecting the reference answer.',
                                'Work independently; do not copy AI labels or another reviewer.',
                                'Set human_review_completed=true only after actual review.',
                                'For partial review, remove all unfinished rows and use --partial.',
                                'Keep original reviewer files; adjudicate disagreements into a third file.']})
    (output / '开始复核.txt').write_text(
        '先阅读 materials.md。两位复核者分别复制 reviewer-1.blank.json 和 reviewer-2.blank.json。\n'
        '填写真实 reviewer、usable、primary_skill、依据段落、primary_operation 与判断理由。\n'
        '技能：detail / inference / main_idea / vocabulary。\n'
        '动作：fact_result / reason_purpose / inference / main_idea / vocabulary / unknown。\n'
        '不能只根据题干关键词判断技能；原文明说的建议或结论仍可能是细节。\n'
        '全部填写后再把 human_review_completed 改为 true。分歧协商结果另存，不覆盖独立复核文件。\n'
        '本目录没有预填 AI 标签或模型预测。materials 中含完整原文，仅在本机使用。\n', encoding='utf-8')
    return {'questions': len(questions), 'human_review': 'pending'}


def agreement(dataset_path, left_path, right_path, output, partial=False):
    dataset = read_json(dataset_path)
    a, b = read_json(left_path), read_json(right_path)
    left, right = reviewed_labels(a, dataset, not partial), reviewed_labels(b, dataset, not partial)
    if a['reviewer'].strip() == b['reviewer'].strip():
        raise DataError('Agreement requires two different independent reviewers')
    common = sorted(left.keys() & right.keys())
    if not common:
        raise DataError('No independently reviewed questions overlap')
    usable = [key for key in common if left[key]['usable'] and right[key]['usable']]
    differences = []
    for key in common:
        fields = [field for field in ('usable', 'primary_skill', 'primary_operation', 'evidence_type', 'evidence_paragraph_ids')
                  if (set(left[key].get(field, [])) != set(right[key].get(field, []))
                      if field == 'evidence_paragraph_ids' else left[key].get(field) != right[key].get(field))]
        if fields:
            differences.append({'question_id': key, 'fields': fields, 'left': left[key], 'right': right[key]})
    score = {}
    for field in ('primary_skill', 'primary_operation'):
        av, bv = [left[k][field] for k in usable], [right[k][field] for k in usable]
        kappa = float(cohen_kappa_score(av, bv)) if len(set(av + bv)) > 1 else None
        score[field] = {'samples': len(usable), 'agreement': sum(x == y for x, y in zip(av, bv)) / len(usable) if usable else None,
                        'cohen_kappa': kappa, 'kappa_scope': 'Only questions both reviewers marked usable'}
    report = {'reviewers': [a['reviewer'], b['reviewer']], 'overlap': len(common), 'scores': score,
              'usability_agreement': sum(left[k]['usable'] == right[k]['usable'] for k in common) / len(common),
              'disagreements': differences, 'input_sha256': [digest(left_path), digest(right_path)],
              'adjudication_completed': False}
    with Path(output).open('x', encoding='utf-8') as stream:
        import json
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'validate', 'agreement', 'score-pairs'))
    parser.add_argument('--dataset', type=Path, default=Path('data/private/development_v2/dataset_v2.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--other', type=Path)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    try:
        if args.action != 'validate' and args.output is None:
            raise DataError('Provide --output')
        if args.action == 'prepare':
            result = prepare(args.dataset, args.output)
        elif args.action == 'validate':
            if args.review is None:
                raise DataError('Provide --review')
            result = {'validated': len(reviewed_labels(read_json(args.review), read_json(args.dataset), not args.partial))}
        elif args.action == 'agreement':
            if args.review is None or args.other is None:
                raise DataError('Provide --review and --other')
            result = agreement(args.dataset, args.review, args.other, args.output, args.partial)
            result = {k: v for k, v in result.items() if k != 'disagreements'}
        else:
            if args.predictions is None or args.review is None:
                raise DataError('Provide --predictions and --review')
            require_human(read_json(args.review))
            from .final_evaluation import score_pairs
            score_pairs(args.predictions, args.review, args.output)
            result = {'output': str(args.output)}
        print(result)
    except (DataError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
