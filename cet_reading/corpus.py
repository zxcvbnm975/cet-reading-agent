"""Read and audit reading MCQs across exams without changing the live practice app."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from .data import read_json
from .holdout import body, sha
from .real_data import BANK, OFFSETS
from .upstream import paragraphs_for, read_catalog

EXAMS = ('cet4', 'cet6', 'kaoyan')


def connect_bank(bank=BANK):
    conn = sqlite3.connect(Path(bank).resolve().as_uri() + '?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def read_corpus(bank=BANK, offsets_path=OFFSETS):
    offsets = read_json(offsets_path)
    passages, questions = read_catalog(SimpleNamespace(connect=lambda: connect_bank(bank)), offsets)
    for p in passages:
        p.update(exam_type='cet4', source_paper_key=p['title'],
                 source_id='cet-practice-v1.5.0', paragraph_method='upstream_offsets_or_material')
    for q in questions:
        q.update(source_question_id=q['question_id'], answer_source='cet-practice-v1.5.0')
    with closing(connect_bank(bank)) as conn:
        materials = conn.execute(
            "SELECT p.exam_type,p.paper_key,m.* FROM section_materials m JOIN papers p ON p.id=m.paper_id "
            "WHERE p.exam_type IN ('cet6','kaoyan') AND m.section IN ('reading1','reading2') "
            "ORDER BY p.exam_type,p.paper_key,m.section,m.group_key").fetchall()
        rows = conn.execute(
            "SELECT p.exam_type,q.* FROM questions q JOIN papers p ON p.id=q.paper_id "
            "WHERE p.exam_type IN ('cet6','kaoyan') AND q.section IN ('reading1','reading2') AND q.qtype='mcq' "
            "ORDER BY p.exam_type,p.paper_key,q.section,q.q_no").fetchall()
    by_section = defaultdict(list)
    mapping = {}
    for row in materials:
        exam, paper, section = row['exam_type'], row['paper_key'], row['section']
        identifier = f'{exam}-{paper}:{section}:{row["group_key"] or "main"}'
        material = json.loads(row['content_json'] or '{}')
        source_paragraphs = material.get('source_paragraphs') or []
        if source_paragraphs:
            chunks = [p.get('text', '').strip() for p in source_paragraphs if p.get('text', '').strip()]
            method = 'source_paragraphs'
        elif material.get('study_paragraphs') or offsets.get(f'{paper}:{section}'):
            chunks = paragraphs_for(material, offsets.get(f'{paper}:{section}'))
            method = 'upstream_offsets_or_material'
        else:
            chunks = [p.strip() for p in re.split(r'\n\s*\n', material.get('passage', '')) if p.strip()]
            method = 'source_blank_lines' if len(chunks) > 1 else 'single_block_unsegmented'
        passage = {
            'passage_id': identifier, 'title': paper, 'source_paper_key': paper,
            'exam_type': exam, 'source_id': 'cet-practice-v1.5.0', 'paragraph_method': method,
            'paragraphs': [{'paragraph_id': f'p{i}', 'text': text} for i, text in enumerate(chunks, 1)],
        }
        passage['duplicate_group_id'] = sha(body(passage))
        passages.append(passage)
        by_section[(exam, paper, section)].append(identifier)
        mapping[(exam, paper, section, row['group_key'] or 'main')] = identifier
    for row in rows:
        exam, paper, section = row['exam_type'], row['paper_key'], row['section']
        key = (exam, paper, section)
        identifier = mapping.get((*key, row['group_key'] or 'main'))
        if identifier is None and len(by_section[key]) == 1:
            identifier = by_section[key][0]
        if identifier is None:
            continue
        options = {o['key']: o['text'] for o in json.loads(row['options_json'] or '[]')
                   if isinstance(o.get('text'), str)}
        questions.append({
            'question_id': f'{exam}-{paper}:{section}:{row["q_no"]}',
            'source_question_id': row['uid'], 'passage_id': identifier,
            'stem': row['stem'] or '', 'options': options, 'reference_answer': row['answer'],
            'reference_explanation': row['analysis_text'], 'answer_source': row['answer_source'] or 'cet-practice-v1.5.0',
            'status': 'reviewed' if row['status'] == 'ok' else 'needs_review',
        })
    return passages, questions


def quality_issues(passage, questions):
    issues = []
    if len(passage['paragraphs']) < 3:
        issues.append('fewer_than_three_source_paragraphs')
    if len(questions) != 5:
        issues.append('not_five_questions')
    if any(q['status'] != 'reviewed' for q in questions):
        issues.append('source_status_needs_review')
    if any(not q['stem'].strip() or set(q['options']) != set('ABCD')
           or any(not v.strip() for v in q['options'].values()) for q in questions):
        issues.append('missing_stem_or_four_options')
    if any(q['reference_answer'] not in q['options'] for q in questions):
        issues.append('missing_or_invalid_reference_answer')
    return issues


def audit(bank=BANK, offsets_path=OFFSETS):
    passages, questions = read_corpus(bank, offsets_path)
    by_passage = defaultdict(list)
    for q in questions:
        by_passage[q['passage_id']].append(q)
    result = {}
    with closing(connect_bank(bank)) as conn:
        for exam in EXAMS:
            articles = [p for p in passages if p['exam_type'] == exam]
            qrows = [q for p in articles for q in by_passage[p['passage_id']]]
            valid = [p for p in articles if not quality_issues(p, by_passage[p['passage_id']])]
            result[exam] = {
                'papers_total': conn.execute('SELECT COUNT(*) FROM papers WHERE exam_type=?', (exam,)).fetchone()[0],
                'reading_passages': len(articles), 'reading_questions': len(qrows),
                'eligible_passages': len(valid),
                'eligible_questions': sum(len(by_passage[p['passage_id']]) for p in valid),
                'available_fields': ['source_question_id', 'source_paper_key', 'stem', 'options',
                                     'reference_answer', 'reference_explanation', 'paragraphs'],
                'fields_with_missing_values': {
                    'stem': sum(not q['stem'].strip() for q in qrows),
                    'four_options': sum(set(q['options']) != set('ABCD') for q in qrows),
                    'answer': sum(q['reference_answer'] not in q['options'] for q in qrows),
                    'explanation': sum(not (q['reference_explanation'] or '').strip() for q in qrows),
                },
                'paragraph_methods': dict(Counter(p['paragraph_method'] for p in articles)),
                'excluded_articles': [{'passage_id': p['passage_id'], 'issues': quality_issues(p, by_passage[p['passage_id']])}
                                      for p in articles if quality_issues(p, by_passage[p['passage_id']])],
            }
    return result
