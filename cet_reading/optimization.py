"""Compare fixed candidates on development data and freeze the selected runtime."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .baseline import predict_skill
from .checkpoint import digest, write_json
from .classification import decision
from .classifier_comparison import folds_for, metrics, summarize_cv
from .data import DataError, SKILLS, fingerprint, read_json
from .experiments import feature_rows, fit_classifier, text_vectorizer
from .holdout import DEFAULT_MANIFEST, assert_development_safe, paper
from .model_bundle import load_bundle, save_bundle
from .study import Study
from .workflow import recommendations
from .workflow_experiment import rec_summary

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'annotations/optimization/protocol.json'
MINORITY = tuple(k for k in SKILLS if k != 'detail')


def fit_candidate(name, rows):
    if name == 'word_lr':
        return fit_classifier(rows)
    if name == 'word_char_lr':
        model = Pipeline([
            ('tfidf', FeatureUnion([('word', text_vectorizer()), ('char', TfidfVectorizer(
                analyzer='char', ngram_range=(3, 5), sublinear_tf=True))])),
            ('classifier', fit_classifier(rows).named_steps['classifier']),
        ])
    elif name == 'word_svc':
        model = Pipeline([('tfidf', text_vectorizer()),
                          ('classifier', LinearSVC(C=1, class_weight='balanced', random_state=42))])
    else:
        raise DataError(f'Unknown classifier candidate {name}')
    return model.fit([r['text'] for r in rows], [r['label'] for r in rows])


def compare_classifiers(dataset, output):
    tr = feature_rows(dataset, 'train', 'stem')
    va = feature_rows(dataset, 'validation', 'stem')
    folds, attempts = folds_for(tr)
    names = ('word_lr', 'word_char_lr', 'word_svc')
    oof = {'rules': [predict_skill(r['text']) for r in tr], **{n: [''] * len(tr) for n in names}}
    for train, valid in folds:
        assert not {tr[i]['group'] for i in train} & {tr[i]['group'] for i in valid}
        for name in names:
            model = fit_candidate(name, [tr[i] for i in train])
            for i, label in zip(valid, model.predict([tr[i]['text'] for i in valid])):
                oof[name][i] = str(label)
    cv = {n: summarize_cv(tr, p, folds) for n, p in oof.items()}

    def key(name):
        row = cv[name]
        return row['fold_mean_macro_f1'], min(row['pooled_oof']['per_skill'][s]['recall'] for s in MINORITY)

    learning = max(names, key=key)
    hybrid = 'hybrid_best_learning'
    oof[hybrid] = [decision(r['text'], guess, 'hybrid')['predicted_skill'] for r, guess in zip(tr, oof[learning])]
    cv[hybrid] = summarize_cv(tr, oof[hybrid], folds)
    chosen = max(cv, key=key)
    write_json(output / 'classifier-selection.json', {'selected_by_training_cv': chosen, 'hybrid_base': learning})
    guesses = {'rules': [predict_skill(r['text']) for r in va]}
    for name in names:
        guesses[name] = fit_candidate(name, tr).predict([r['text'] for r in va]).tolist()
    guesses[hybrid] = [decision(r['text'], guess, 'hybrid')['predicted_skill'] for r, guess in zip(va, guesses[learning])]
    exams = {p['passage_id']: p['exam_type'] for p in dataset['passages']}
    by_id = {q['question_id']: exams[q['passage_id']] for q in dataset['questions']}
    actual = [r['label'] for r in va]
    validation = {}
    for name, predicted in guesses.items():
        report = metrics(actual, predicted)
        report['by_exam'] = {exam: metrics([a for i, a in enumerate(actual) if by_id[va[i]['question_id']] == exam],
                                           [p for i, p in enumerate(predicted) if by_id[va[i]['question_id']] == exam])
                             for exam in sorted(set(by_id.values()))}
        validation[name] = report
    baseline = validation['rules']
    contender = validation[chosen]
    passed = (contender['macro_f1'] >= baseline['macro_f1']
              and all(contender['per_skill'][s]['recall'] >= baseline['per_skill'][s]['recall'] for s in MINORITY))
    write_json(output / 'classifier-predictions.json', {
        'grouped_oof': {n: [{'question_id': r['question_id'], 'actual': r['label'], 'predicted': g}
                            for r, g in zip(tr, p)] for n, p in oof.items()},
        'development': {n: [{'question_id': r['question_id'], 'exam': by_id[r['question_id']],
                             'actual': r['label'], 'predicted': g} for r, g in zip(va, p)]
                        for n, p in guesses.items()},
        'folds': [{'train': [tr[i]['question_id'] for i in a], 'validation': [tr[i]['question_id'] for i in b]}
                  for a, b in folds],
    })
    return {'cv': cv, 'development': validation, 'fold_attempts': attempts,
            'selected_by_training_cv': chosen, 'hybrid_base': learning,
            'deployment_guard_passed': passed}


def comparison_rows(study, labels, query_ids, candidate_ids, configs):
    results = {name: [] for name in configs}
    pool_audit = []
    for key in query_ids:
        q = study.questions[key]
        p = study.passages[q['passage_id']]
        target = labels[key]
        eligible = set()
        for candidate in candidate_ids:
            cq = study.questions[candidate]
            cp = study.passages[cq['passage_id']]
            if (cq['status'] == 'reviewed' and cq['reference_answer'] in cq['options']
                    and paper(cp['passage_id']) != paper(p['passage_id'])
                    and cp['duplicate_group_id'] != p['duplicate_group_id']
                    and cp['normalized_body_sha256'] != p['normalized_body_sha256']):
                eligible.add(candidate)
        relevant = eligible & {cid for cid in candidate_ids if labels[cid] == target}
        groups = {study.passages[study.questions[cid]['passage_id']]['duplicate_group_id'] for cid in relevant}
        pool_audit.append({'question_id': key, 'skill': target, 'eligible_count': len(eligible),
                           'same_skill_count': len(relevant), 'same_skill_groups': len(groups),
                           'oracle_p_at_3': min(3, len(groups)) / 3})
        seen = set(study.questions) - eligible
        for name, config in configs.items():
            items, meta = recommendations(study, key, target, seen, config)
            ids = [item['question_id'] for item in items]
            results[name].append({'question_id': key, 'skill': target, 'ids': ids,
                                  'relevant': [labels[cid] == target for cid in ids], 'meta': meta})
    return results, pool_audit


def summarize(rows):
    report = rec_summary(rows)
    report['skill_macro_p_at_3'] = sum(r['precision_at_3'] for r in report['by_skill'].values()) / len(report['by_skill'])
    supported = [r['precision_at_3'] for s, r in report['by_skill'].items() if s in MINORITY]
    report['minority_macro_p_at_3'] = sum(supported) / len(supported) if supported else None
    return report


def write_pair_packet(output, study, rows):
    pairs = sorted({(r['question_id'], key) for values in rows.values() for r in values for key in r['ids']})
    required = sorted({key for pair in pairs for key in pair})
    write_json(output / 'pairs.blank.json', {'reviewer': '', 'pairs': [
        {'query_id': query, 'candidate_id': candidate, 'relevant': None, 'note': ''}
        for query, candidate in pairs]})
    passages = {study.questions[key]['passage_id'] for key in required}
    write_json(output / 'materials.json', {
        'passages': [{k: study.passages[key][k] for k in ('passage_id', 'paragraphs')} for key in sorted(passages)],
        'questions': [{k: study.questions[key][k] for k in
                       ('question_id', 'passage_id', 'stem', 'options', 'reference_answer')} for key in required],
        'instructions': 'Judge whether the candidate practices the source question skill using both passages. Score independently of topic. Record borderline judgments in note.'})
    return len(pairs)


def run(dataset_path, output, review_output):
    dataset = read_json(dataset_path)
    assert_development_safe(dataset, forbid_test=True)
    holdout_hash = digest(DEFAULT_MANIFEST)
    output.mkdir(parents=True, exist_ok=False)
    protocol = read_json(PROTOCOL)
    write_json(output / 'protocol.json', protocol)
    classifiers = compare_classifiers(dataset, output)
    if classifiers['selected_by_training_cv'] != 'rules' and classifiers['deployment_guard_passed']:
        raise DataError('Selected learning classifier requires runtime integration and score validation before promotion')
    bundle, info = load_bundle(dataset, ROOT / 'artifacts/workflow-active-v1')
    study = Study(dataset, bundle=bundle)
    labels = {a['question_id']: a['primary_skill'] for a in dataset['annotations']}
    query_ids = [r['question_id'] for r in feature_rows(dataset, 'validation', 'stem')]
    old = study.workflow_config['recommendation']
    configs = {'active_v1': old,
               **{n: {**old, 'method': 'ablation', 'skill_signal': n} for n in
                  ('similarity', 'rules', 'model', 'combined')}}
    predictions, audit = comparison_rows(study, labels, query_ids, query_ids, configs)
    reports = {k: summarize(v) for k, v in predictions.items()}
    original = reports['active_v1']

    def eligible(row):
        overall = row['precision_at_3'] >= original['precision_at_3'] and row['coverage'] >= original['coverage']
        per_skill = all(row['by_skill'][s]['precision_at_3'] >= original['by_skill'][s]['precision_at_3'] for s in MINORITY)
        improvement = (row['minority_macro_p_at_3'] > original['minority_macro_p_at_3']
                       or row['precision_given_output'] > original['precision_given_output'])
        return overall and per_skill and improvement

    promotions = [name for name in configs if name != 'active_v1' and eligible(reports[name])]
    choice = max(promotions, key=lambda n: (reports[n]['minority_macro_p_at_3'],
                                            reports[n]['precision_given_output'], reports[n]['coverage']),
                 default='active_v1')
    config = deepcopy(study.workflow_config)
    config.update(version='reading-workflow-optimization-v1', recommendation=configs[choice])
    info = save_bundle(dataset, output / 'model', study.classifier_config, config)
    write_json(output / 'selection.json', {'classifier_config': study.classifier_config, 'workflow_config': config})
    write_json(output / 'recommendation-predictions.json', predictions)
    write_json(output / 'candidate-pool.json', audit)
    write_json(output / 'metrics.json', {'dataset_sha256': fingerprint(dataset), 'holdout_sha256': holdout_hash,
               'classifier': classifiers, 'recommendation': reports, 'selection': choice,
               'promotable': promotions, 'model': info, 'final_holdout_evaluated': False,
               'recommendation_pairs_to_review': write_pair_packet(review_output, study, predictions)})
    if digest(DEFAULT_MANIFEST) != holdout_hash:
        raise DataError('Holdout manifest changed during development')
    print({'classifier': classifiers['selected_by_training_cv'], 'recommendation': choice, 'model': info['version']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/private/development_v2/dataset_v2.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review-output', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.dataset, args.output, args.review_output)
    except (DataError, OSError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
