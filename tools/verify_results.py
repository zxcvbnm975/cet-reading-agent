"""Recompute report metrics from public numeric records (no ML dependencies)."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ('detail', 'inference', 'main_idea', 'vocabulary')


def classification(rows, prediction):
    actual = [r['human_skill'] for r in rows]
    guessed = [r[prediction] for r in rows]
    f1 = []
    for skill in SKILLS:
        tp = sum(a == skill and p == skill for a, p in zip(actual, guessed))
        fp = sum(a != skill and p == skill for a, p in zip(actual, guessed))
        fn = sum(a == skill and p != skill for a, p in zip(actual, guessed))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    return {'samples': len(rows), 'correct': sum(a == p for a, p in zip(actual, guessed)),
            'accuracy': sum(a == p for a, p in zip(actual, guessed)) / len(rows),
            'macro_f1': sum(f1) / 4, 'support': dict(Counter(actual))}


def evidence(rows):
    local = [r for r in rows if r.get('evidence_type', 'local') == 'local']
    return {'local_count': len(local), **{
        f'hit_at_{k}': sum(bool(set(r['gold_paragraphs']) & set(r['returned_paragraphs'][:k]))
                           for r in local) / len(local) for k in (1, 2)}}


def recommendations(rows):
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Recommendation query IDs must be unique and nonempty')
    for row in rows:
        if (len(row['candidates']) > 3 or len(row['candidates']) != len(row['relevant'])
                or len(set(row['candidates'])) != len(row['candidates'])
                or not all(type(value) is bool for value in row['relevant'])):
            raise ValueError('Invalid recommendation record')
    per_skill = {s: [r for r in rows if r['skill'] == s] for s in SKILLS}
    by_skill = {s: sum(sum(r['relevant']) for r in group) / (3 * len(group)) if group else 0
                for s, group in per_skill.items()}
    returned = sum(len(r['candidates']) for r in rows)
    return {'queries': len(rows), 'returned': returned,
            'precision_at_3': sum(sum(r['relevant']) for r in rows) / (3 * len(rows)),
            'skill_macro_p_at_3': sum(by_skill.values()) / 4, 'by_skill': by_skill,
            'coverage': sum(bool(r['candidates']) for r in rows) / len(rows)}


def run():
    manifest = json.loads((ROOT / 'evidence/manifest.json').read_text(encoding='utf8'))
    path = ROOT / 'evidence/report-records.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['report_records_sha256']:
        raise ValueError('Evidence record checksum mismatch')
    data = json.loads(path.read_text(encoding='utf8'))
    validation = data['validation']
    if len(validation) != 40 or len({r['id'] for r in validation}) != 40:
        raise ValueError('Expected 40 distinct validation records')
    blind = data['blind_recommendation_snapshot']
    result = {
        'rules_human': classification(validation, 'rule_prediction'),
        'lr_human': classification(validation, 'lr_prediction'),
        'retrieval_human': evidence(validation),
        'blind_recommendation': recommendations(blind),
        'human_skill_recommendation': recommendations(data['human_skill_recommendations']),
        'ai_proxy_ablation': {name: recommendations(rows) for name, rows in data['ai_proxy_ablation'].items()},
        'isolated_smoke': {'classification': classification(data['isolated_smoke'], 'rule_prediction'),
                           'retrieval': evidence(data['isolated_smoke']),
                           'recommendation': 'not_assessable_no_candidates'},
    }
    pairs = [(r['id'], c) for r in blind for c in r['candidates']]
    if len(pairs) != 118 or len(set(pairs)) != 118:
        raise ValueError('Expected 118 distinct blind judgments')
    result['ai_human_skill_agreement'] = sum(r['ai_skill'] == r['human_skill'] for r in validation) / 40
    expected = manifest['expected']
    checks = {
        'rules_macro_f1': result['rules_human']['macro_f1'],
        'lr_macro_f1': result['lr_human']['macro_f1'],
        'retrieval_hit_at_2': result['retrieval_human']['hit_at_2'],
        'blind_p_at_3': result['blind_recommendation']['precision_at_3'],
        'blind_macro_p_at_3': result['blind_recommendation']['skill_macro_p_at_3'],
        'current_soft_p_at_3': result['ai_proxy_ablation']['current_soft']['precision_at_3'],
        'without_lr_p_at_3': result['ai_proxy_ablation']['soft_without_lr']['precision_at_3'],
        'isolated_accuracy': result['isolated_smoke']['classification']['accuracy'],
        'isolated_hit_at_2': result['isolated_smoke']['retrieval']['hit_at_2'],
    }
    for key, value in checks.items():
        if abs(value - expected[key]) > 1e-12:
            raise ValueError(f'Recomputed metric differs: {key}: {value} != {expected[key]}')
    return result


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
