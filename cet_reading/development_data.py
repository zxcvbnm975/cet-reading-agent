"""Prepare traceable cross-exam development annotations; never score the final holdout."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .checkpoint import digest, write_json
from .corpus import audit, quality_issues, read_corpus
from .data import DataError, SKILLS, model_rows, read_json, validate
from .holdout import DEFAULT_MANIFEST, body, load_manifest, sha, shingles, similarity
from .real_data import BANK, OFFSETS
from .upstream import ROOT

DIRECTORY = ROOT / 'annotations/development_v2'
PRIVATE = ROOT / 'data/private/development_v2'
SPLIT_MANIFEST = DIRECTORY / 'split_manifest_v2.json'
NEW_IDS = (
    'cet4-2020-07-1:reading2:passage',
    'cet4-2020-12-1:reading2:passage',
    'cet4-2022-06-2:reading1:passage',
    'cet4-2023-06-3:reading1:passage',
    'cet4-2022-12-3:reading2:passage',
    'cet4-2024-06-1:reading2:passage',
    'cet4-2024-06-2:reading1:passage',
    'cet4-2026-06-1:reading2:passage',
    'cet6-2016-06-1:reading2:passage',
    'cet6-2017-12-1:reading1:passage',
    'cet6-2015-06-3:reading2:passage',
    'cet6-2016-12-2:reading2:passage',
    'cet6-2017-06-2:reading2:passage',
    'cet6-2018-06-3:reading1:passage',
    'cet6-2019-06-3:reading1:passage',
    'cet6-2023-06-1:reading1:passage',
    'kaoyan-2015-kaoyan-1:reading1:text_3',
    'kaoyan-2016-kaoyan-1:reading1:text_1',
    'kaoyan-2017-kaoyan-1:reading1:text_1',
    'kaoyan-2018-kaoyan-1:reading1:text_2',
    'kaoyan-2019-kaoyan-2:reading1:text_1',
    'kaoyan-2020-kaoyan-2:reading1:text_4',
    'kaoyan-2024-kaoyan-1:reading1:text_3',
    'kaoyan-2025-kaoyan-1:reading1:text_4',
)


def selection():
    passages, questions = read_corpus()
    available = {p['passage_id']: p for p in passages}
    by_passage = defaultdict(list)
    for q in questions:
        by_passage[q['passage_id']].append(q)
    historical = read_json(ROOT / 'annotations/cet4_experiment/passage_splits.json')
    old_ids = [key for keys in historical.values() for key in keys]
    selected = [available[key] for key in old_ids + list(NEW_IDS)]
    if len({p['passage_id'] for p in selected}) != len(selected):
        raise DataError('Selected article twice')
    pool = {p['passage_id'] for p in read_json(ROOT / 'annotations/evaluation/development_pool_v1.json')['passages']}
    reserved = load_manifest()['quarantined_passages']
    reserved_ids = {p['passage_id'] for p in reserved}
    reserved_articles = [available[key] for key in reserved_ids]
    reserved_terms = [shingles(p) for p in reserved_articles]
    for p in selected:
        key = p['passage_id']
        if quality_issues(p, by_passage[key]):
            raise DataError(f'Source quality issue: {key}: {quality_issues(p, by_passage[key])}')
        if p['exam_type'] == 'cet4' and key not in pool:
            raise DataError(f'Article outside the allowed development pool: {key}')
        terms = shingles(p)
        if key in reserved_ids or any(similarity(terms, t) >= 0.75 for t in reserved_terms):
            raise DataError(f'Final-holdout duplicate: {key}')
    old_terms = [shingles(available[key]) for key in old_ids]
    new_terms = []
    for key in NEW_IDS:
        terms = shingles(available[key])
        if any(similarity(terms, t) >= 0.75 for t in old_terms + new_terms):
            raise DataError(f'Supplement is a duplicate instead of a new article: {key}')
        new_terms.append(terms)
    return selected, [q for p in selected for q in by_passage[p['passage_id']]]


def prepare():
    path = DIRECTORY / 'selection.json'
    if path.exists():
        raise DataError('Selection already recorded; preserve this version')
    passages, questions = selection()
    write_json(DIRECTORY / 'corpus_audit.json', audit())
    manifest = {
        'dataset_id': 'english-reading-development-v2',
        'purpose': 'Development annotation only; no final holdout metrics',
        'bank_sha256': digest(BANK), 'offsets_sha256': digest(OFFSETS),
        'final_holdout_sha256': digest(DEFAULT_MANIFEST),
        'historical_passages': 16, 'additional_passages': 24,
        'selection_bias': 'Purposive enrichment for rare-skill cues, not a random population sample. All five questions of each chosen article retained.',
        'new_passage_ids': list(NEW_IDS),
        'passages': [{k: p[k] for k in ('passage_id', 'exam_type', 'source_paper_key', 'paragraph_method')}
                     | {'normalized_body_sha256': sha(body(p)),
                        'question_ids': [q['question_id'] for q in questions if q['passage_id'] == p['passage_id']]}
                     for p in passages],
    }
    write_json(path, manifest)
    path.with_suffix('.sha256').write_text(digest(path) + '\n', encoding='ascii')
    # Keep source text locally; do not expose upstream explanations to the labeling pass.
    write_json(PRIVATE / 'annotation_packet.json', {
        'passages': [p for p in passages if p['passage_id'] in NEW_IDS],
        'questions': [{k: v for k, v in q.items() if k != 'reference_explanation'}
                      for q in questions if q['passage_id'] in NEW_IDS],
    })
    return {'passages': len(passages), 'questions': len(questions), 'additional_passages': 24}


def annotation_rows(questions):
    old_path = ROOT / 'annotations/cet4_experiment/simulated_review/labels_ai_simulated.json'
    old = read_json(old_path)
    old_review = {row['question_id']: row for row in read_json(
        ROOT / 'annotations/cet4_experiment/simulated_review/question_review_log.json')['records']}
    additional_path = DIRECTORY / 'labels_ai_additional.json'
    additional = read_json(additional_path)
    expected_new = {q['question_id'] for q in questions if q['passage_id'] in NEW_IDS}
    if set(additional['labels']) != expected_new:
        raise DataError('Additional labels do not cover exactly the selected 120 questions')
    annotations = []
    for q in questions:
        key = q['question_id']
        if key in old['labels']:
            skill, evidence, rationale = old['labels'][key]
            attention = old_review[key]['needs_human_attention']
            issue = 'Historical boundary case; see archived question_review_log.json' if attention else ''
            provenance, source = old['provenance'], old_path
        else:
            skill, evidence, rationale, issue = additional['labels'][key]
            attention = bool(issue)
            provenance, source = additional['provenance'], additional_path
        if skill not in SKILLS or not rationale.strip():
            raise DataError(f'Invalid skill or empty rationale: {key}')
        blocked = issue.startswith('source_alignment_disputed:') or issue.startswith('source_alignment_disputed：')
        if blocked:
            q['source_status'] = q['status']
            q['status'] = 'needs_review'
        annotations.append({
            'question_id': key, 'primary_skill': skill,
            'evidence_type': 'global' if evidence is None else ('local' if evidence else 'unavailable'),
            'evidence_paragraph_ids': evidence or [], 'rationale': rationale,
            'status': 'ai_provisional', 'provenance': provenance, 'annotator': 'Codex',
            'source_annotation_file': source.relative_to(ROOT).as_posix(),
            'needs_human_attention': attention, 'review_issue': issue,
            'blocked_for_training': blocked, 'independent_human_review': False,
        })
    return annotations


def article_groups(passages):
    """Connected components of same-paper, exact-duplicate and near-duplicate edges."""
    parents = {p['passage_id']: p['passage_id'] for p in passages}
    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    def union(a, b):
        a, b = sorted((find(a), find(b)))
        parents[b] = a
    terms = {p['passage_id']: shingles(p) for p in passages}
    for i, a in enumerate(passages):
        for b in passages[i + 1:]:
            same_paper = (a['exam_type'], a['source_paper_key']) == (b['exam_type'], b['source_paper_key'])
            if same_paper or similarity(terms[a['passage_id']], terms[b['passage_id']]) >= 0.75:
                union(a['passage_id'], b['passage_id'])
    groups = defaultdict(list)
    for p in passages:
        groups[find(p['passage_id'])].append(p['passage_id'])
    return {'group-' + sha('\n'.join(sorted(ids)))[:20]: sorted(ids) for ids in groups.values()}


def choose_split(passages, questions, annotations, groups):
    by_id = {p['passage_id']: p for p in passages}
    labels = {a['question_id']: a['primary_skill'] for a in annotations}
    eligible = [q for q in questions if q['status'] == 'reviewed']
    total = Counter(labels[q['question_id']] for q in eligible)
    exam_total = Counter(by_id[q['passage_id']]['exam_type'] for q in eligible)
    target = round(len(eligible) * 0.2)
    group_counts = {g: sum(q['passage_id'] in ids for q in eligible) for g, ids in groups.items()}
    group_for = {pid: g for g, ids in groups.items() for pid in ids}
    exam_skill_total = Counter((by_id[q['passage_id']]['exam_type'], labels[q['question_id']]) for q in eligible)
    exam_skill_groups = defaultdict(set)
    for q in eligible:
        exam_skill_groups[(by_id[q['passage_id']]['exam_type'], labels[q['question_id']])].add(group_for[q['passage_id']])
    best = None
    # Labels are used for development stratification, never a model's predictions.
    for attempt in range(4096):
        order = sorted(groups, key=lambda g: sha(f'development-v2-split-20261121:{attempt}:{g}'))
        selected, size = [], 0
        for group in order:
            if size >= target:
                break
            selected.append(group)
            size += group_counts[group]
        ids = {pid for g in selected for pid in groups[g]}
        rows = [q for q in eligible if q['passage_id'] in ids]
        counts = Counter(labels[q['question_id']] for q in rows)
        exam_counts = Counter(by_id[q['passage_id']]['exam_type'] for q in rows)
        exam_skills = Counter((by_id[q['passage_id']]['exam_type'], labels[q['question_id']]) for q in rows)
        if any(counts[s] < 2 or total[s] - counts[s] < 2 for s in SKILLS):
            continue
        if any(exam_counts[e] < 5 or exam_total[e] - exam_counts[e] < 5 for e in exam_total):
            continue
        # Preserve each exam's skill coverage when that skill spans two or more
        # independent groups. A singleton (e.g. CET-6 vocabulary) cannot be split.
        if any(len(gs) >= 2 and (exam_skills[key] == 0 or exam_skills[key] == exam_skill_total[key])
               for key, gs in exam_skill_groups.items()):
            continue
        score = (abs(size - target), sum(abs(exam_counts[e] - exam_total[e] * .2) for e in exam_total),
                 sum(abs(counts[s] - total[s] * .2) for s in SKILLS), attempt)
        if best is None or score < best[0]:
            best = (score, ids)
    if best is None:
        raise DataError('Cannot form grouped development split with sufficient class coverage')
    validation = best[1]
    return {'train': sorted(set(by_id) - validation), 'validation': sorted(validation)}, best[0][-1]


def build(output=PRIVATE / 'dataset_v2.json'):
    output = Path(output)
    if output.exists():
        raise DataError('Dataset output exists; choose a new output path')
    selection_path = DIRECTORY / 'selection.json'
    if digest(selection_path) != selection_path.with_suffix('.sha256').read_text().strip():
        raise DataError('Selection checksum differs')
    manifest = read_json(selection_path)
    if (digest(BANK) != manifest['bank_sha256'] or digest(OFFSETS) != manifest['offsets_sha256']
            or digest(DEFAULT_MANIFEST) != manifest['final_holdout_sha256']):
        raise DataError('Source or final holdout changed')
    passages, questions = selection()
    if [p['passage_id'] for p in passages] != [p['passage_id'] for p in manifest['passages']]:
        raise DataError('Selection IDs differ')
    annotations = annotation_rows(questions)
    groups = article_groups(passages)
    split_path = SPLIT_MANIFEST
    inputs = {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in (
        selection_path, DIRECTORY / 'labels_ai_additional.json',
        ROOT / 'annotations/cet4_experiment/simulated_review/labels_ai_simulated.json',
        ROOT / 'annotations/annotation_guide.md')}
    if split_path.exists():
        if digest(split_path) != split_path.with_suffix('.sha256').read_text().strip():
            raise DataError('Development split checksum differs')
        split_info = read_json(split_path)
        if split_info['inputs_sha256'] != inputs or split_info['groups'] != groups:
            raise DataError('Inputs differ from the frozen development split')
    else:
        splits, attempt = choose_split(passages, questions, annotations, groups)
        split_info = {
            'dataset_id': manifest['dataset_id'], 'role': 'development_only',
            'inputs_sha256': inputs, 'groups': groups, 'splits': splits,
            'method': 'Same-paper and duplicate components; deterministic grouped label-stratification on development labels only.',
            'per_exam_coverage': 'Each skill spans both partitions when it occurs in at least two independent groups.',
            'seed_prefix': 'development-v2-split-20261121', 'selected_attempt': attempt,
            'test': 'No final-test article or metric is included.',
        }
    group_for = {pid: g for g, ids in groups.items() for pid in ids}
    split_for = {pid: split for split, ids in split_info['splits'].items() for pid in ids}
    for p in passages:
        p.update(split=split_for[p['passage_id']], duplicate_group_id=group_for[p['passage_id']])
    dataset = {
        'dataset_id': manifest['dataset_id'], 'version': '2.0', 'kind': 'real_ai_pilot',
        'annotation_provenance': 'ai_assisted_unverified',
        'annotation_provenance_details': {'historical_80': 'ai_simulated_review', 'additional_120': 'ai_assisted_unverified'},
        'purpose': 'development_only',
        'sources': [{'source_id': 'cet-practice-v1.5.0', 'usage_basis': 'Local development annotation of downloaded release',
                     'redistribution_allowed': False}],
        'passages': passages, 'questions': questions, 'annotations': annotations,
    }
    summary = validate(dataset)
    # Check that the declared group split also matches actual lexical similarity.
    cross = [similarity(shingles(a), shingles(b)) for a in passages for b in passages
             if a['split'] == 'train' and b['split'] == 'validation']
    if max(cross, default=0) >= .75:
        raise DataError('Near duplicate across training and validation')
    write_json(output, dataset)
    if not split_path.exists():
        write_json(split_path, split_info)
        split_path.with_suffix('.sha256').write_text(digest(split_path) + '\n', encoding='ascii')
    labels_path = DIRECTORY / 'labels_ai_additional.json'
    labels_path.with_suffix('.sha256').write_text(digest(labels_path) + '\n', encoding='ascii')
    stats = statistics(dataset, summary)
    stats['max_train_validation_trigram_jaccard'] = max(cross, default=0)
    stats['frozen_holdout_unchanged'] = digest(DEFAULT_MANIFEST) == manifest['final_holdout_sha256']
    write_json(DIRECTORY / 'statistics.json', stats)
    write_json(DIRECTORY / 'review_queue.json', {
        'status': 'pending_human_review', 'items': [a for a in annotations if a['needs_human_attention']],
        'all_annotations_remain_ai_provisional': True,
    })
    return stats


def statistics(dataset, summary):
    passages = {p['passage_id']: p for p in dataset['passages']}
    questions = {q['question_id']: q for q in dataset['questions']}
    annotations = dataset['annotations']
    def counts(rows):
        return {s: sum(a['primary_skill'] == s for a in rows) for s in SKILLS}
    by_exam = {}
    for exam in ('cet4', 'cet6', 'kaoyan'):
        rows = [a for a in annotations if passages[questions[a['question_id']]['passage_id']]['exam_type'] == exam]
        by_exam[exam] = {
            'passages': sum(p['exam_type'] == exam for p in passages.values()), 'questions': len(rows),
            'all_class_counts': counts(rows),
            'usable_by_split': {split: counts([a for a in rows if questions[a['question_id']]['status'] == 'reviewed'
                and passages[questions[a['question_id']]['passage_id']]['split'] == split]) for split in ('train', 'validation')},
            'final_test_status': {skill: 'not_evaluated' for skill in SKILLS},
            'validation_coverage': {skill: (
                'small_development_sample' if any(a['primary_skill'] == skill
                    and questions[a['question_id']]['status'] == 'reviewed'
                    and passages[questions[a['question_id']]['passage_id']]['split'] == 'validation'
                    for a in rows) else 'not_assessable_no_validation_samples') for skill in SKILLS},
        }
    new = [a for a in annotations if questions[a['question_id']]['passage_id'] in NEW_IDS]
    return {
        'dataset': summary, 'additional_passages': len(NEW_IDS), 'additional_questions': len(new),
        'historical_all_80_class_counts': counts([a for a in annotations if a not in new]),
        'additional_class_counts': counts(new), 'combined_class_counts': counts(annotations),
        'usable_by_split': {split: dict(Counter(row['label'] for row in model_rows(dataset, split))) for split in ('train', 'validation')},
        'passages_by_split': dict(Counter(p['split'] for p in passages.values())),
        'by_exam': by_exam,
        'blocked_questions': [q['question_id'] for q in questions.values() if q['status'] != 'reviewed'],
        'attention_count': sum(a['needs_human_attention'] for a in annotations),
        'human_review_completed': False, 'final_test_evaluated': False,
        'limitations': ['Purposeful rare-skill enrichment is not a population distribution estimate.',
                       'Rare skills concentrate in postgraduate exams; evaluate each exam separately.',
                       'All skill and evidence annotations remain AI provisional.',
                       'Four-option/five-question inclusion excludes older four-question passages without implying source errors.'],
    }


def review_packet(dataset_path=PRIVATE / 'dataset_v2.json'):
    dataset = read_json(dataset_path)
    annotations = {a['question_id']: a for a in dataset['annotations']}
    by_passage = defaultdict(list)
    for q in dataset['questions']:
        by_passage[q['passage_id']].append(q)
    lines = ['# 开发集辅助复核材料', '',
             '这里展示AI建议，属于辅助复核材料，不是隐藏AI标签的独立复标。200题均未完成独立人工复核，35题优先关注。',
             '复核后另存新版本，并填写实际复核人、时间、保留或修改理由；不要覆盖冻结标签和划分。', '']
    for p in dataset['passages']:
        lines += [f'## {p["passage_id"]}', '', f'考试：{p["exam_type"]}；开发划分：{p["split"]}', '']
        for paragraph in p['paragraphs']:
            lines += [f'**{paragraph["paragraph_id"]}** {paragraph["text"]}', '']
        for q in by_passage[p['passage_id']]:
            a = annotations[q['question_id']]
            lines += [f'### {q["question_id"]}', '', q['stem'], '']
            lines.extend(f'- {key}. {q["options"][key]}' for key in 'ABCD')
            lines += ['', f'来源答案：{q["reference_answer"]}；AI技能：{a["primary_skill"]}；来源：{a["provenance"]}',
                      f'依据：{a["evidence_type"]} {", ".join(a["evidence_paragraph_ids"])}',
                      f'理由：{a["rationale"]}', f'待确认：{a["review_issue"] or "无额外提示，仍需人工核对"}',
                      f'阻止训练：{a["blocked_for_training"]}', '']
    output = PRIVATE / '辅助复核材料.md'
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'output': str(output), 'questions': len(annotations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'build', 'review-packet'))
    parser.add_argument('--output', type=Path, default=PRIVATE / 'dataset_v2.json')
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            result = prepare()
        elif args.action == 'review-packet':
            result = review_packet()
        else:
            result = build(args.output)
    except (DataError, OSError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
