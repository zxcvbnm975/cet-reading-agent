"""Small, preregistered classifier comparison on grouped development data only."""
from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import sklearn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .baseline import RULE_VERSION
from .checkpoint import digest, write_json
from .classification import EXPLICIT_RULES, EXPLICIT_RULE_VERSION, decision, policy
from .data import DataError, SKILLS, fingerprint, model_rows, read_json, validate
from .development_data import DIRECTORY, PRIVATE, SPLIT_MANIFEST
from .experiments import feature_rows, fit_classifier
from .holdout import DEFAULT_MANIFEST, assert_development_safe, sha
from .model_bundle import load_bundle, save_bundle
from .study import Study
from .upstream import ROOT


def metrics(actual, predicted):
    if not actual:
        return {'status': 'not_assessable_no_samples', 'samples': 0}
    report = classification_report(actual, predicted, labels=list(SKILLS), output_dict=True, zero_division=0)
    return {
        'samples': len(actual), 'macro_f1': report['macro avg']['f1-score'],
        'accuracy': sum(a == b for a, b in zip(actual, predicted)) / len(actual),
        'per_skill': {s: {**report[s], 'coverage_status': 'supported' if report[s]['support'] else 'not_assessable_no_samples'}
                      for s in SKILLS},
        'confusion_matrix_labels': list(SKILLS),
        'confusion_matrix': confusion_matrix(actual, predicted, labels=list(SKILLS)).tolist(),
    }


def folds_for(rows):
    actual = [r['label'] for r in rows]
    groups = [r['group'] for r in rows]
    attempts = []
    for n in (3, 2):
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=42)
        splits = list(splitter.split(np.zeros(len(rows)), actual, groups))
        valid = all({actual[i] for i in train} == set(SKILLS)
                    and {actual[i] for i in val} == set(SKILLS) for train, val in splits)
        attempts.append({'n_splits': n, 'all_skills_in_each_training_and_validation_fold': valid})
        if valid:
            return splits, attempts
    raise DataError('Too few independent skill groups for two-fold cross-validation')


def summarize_cv(rows, predictions, splits):
    actual = [r['label'] for r in rows]
    reports = [metrics([actual[i] for i in val], [predictions[i] for i in val]) for _, val in splits]
    return {'fold_mean_macro_f1': mean(r['macro_f1'] for r in reports),
            'fold_std_macro_f1': pstdev(r['macro_f1'] for r in reports),
            'pooled_oof': metrics(actual, predictions), 'folds': reports}


def full_predictions(model, rows, questions, strategy):
    model_predictions = model.predict([r['text'] for r in rows])
    return [decision(questions[row['question_id']]['stem'], guess, strategy)
            for row, guess in zip(rows, model_predictions)]


def run(dataset_path, output):
    dataset_path, output = Path(dataset_path), Path(output)
    if output.exists():
        raise DataError('Comparison output exists; use a new directory')
    dataset = read_json(dataset_path)
    summary = validate(dataset)
    assert_development_safe(dataset, forbid_test=True)
    if dataset.get('purpose') != 'development_only' or any(p['split'] == 'test' for p in dataset['passages']):
        raise DataError('This comparison accepts the development-only train/validation dataset')
    frozen_split = read_json(SPLIT_MANIFEST)
    if digest(SPLIT_MANIFEST) != SPLIT_MANIFEST.with_suffix('.sha256').read_text().strip():
        raise DataError('Development split checksum differs')
    for name, expected in frozen_split['inputs_sha256'].items():
        if digest(ROOT / name) != expected:
            raise DataError(f'Frozen development input changed: {name}')
    if fingerprint(dataset) != read_json(DIRECTORY / 'statistics.json')['dataset']['sha256']:
        raise DataError('Dataset differs from the frozen development statistics')
    actual_splits = {split: sorted(p['passage_id'] for p in dataset['passages'] if p['split'] == split)
                     for split in ('train', 'validation')}
    if actual_splits != frozen_split['splits']:
        raise DataError('Dataset split differs')
    holdout_hash = digest(DEFAULT_MANIFEST)
    questions = {q['question_id']: q for q in dataset['questions']}
    passages = {p['passage_id']: p for p in dataset['passages']}
    labels = {a['question_id']: a for a in dataset['annotations']}
    train = model_rows(dataset, 'train')
    val = model_rows(dataset, 'validation')
    splits, fold_attempts = folds_for(train)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        'purpose': 'Development comparison; no final-test evaluation',
        'dataset_sha256': fingerprint(dataset), 'dataset_file_sha256': digest(dataset_path),
        'development_split_sha256': digest(SPLIT_MANIFEST), 'final_holdout_sha256': holdout_hash,
        'training_samples': len(train), 'validation_samples': len(val),
        'training_groups': len({r['group'] for r in train}),
        'software': {'python': platform.python_version(), 'sklearn': sklearn.__version__},
        'selection': {
            'feature': 'Highest training-only grouped CV fold-mean Macro-F1 at C=1; then pooled OOF; tie prefers stem.',
            'C': 'Only selected feature mode: 0.5, 1, 2. Highest grouped CV fold mean; then pooled OOF; tie prefers 1, 0.5, 2.',
            'strategy': 'A/B/C/tuned-LR/D ranked by CV fold mean then pooled OOF; exact ties prefer A,B,C,tuned-LR,D.',
            'validation': 'Evaluated after writing selected configuration; never used to select feature/C/strategy.',
        },
        'baseline_version': RULE_VERSION,
        'explicit_rule_version': EXPLICIT_RULE_VERSION, 'explicit_rules': EXPLICIT_RULES,
        'rule_scores': 'Rule decisions never receive invented class probabilities; LR scores remain reference-only.',
        'vocabulary_fit': 'Within each CV training fold; complete training partition for validation evaluation.',
        'recommendation_vocabulary': 'Independent stem-plus-options train-only TF-IDF, unaffected by classifier feature/C.',
        'fold_attempts': fold_attempts,
        'limitations': ['AI provisional labels, including labels created by the same agent.',
                       'Purposive enrichment and small per-exam support.',
                       'OOF scores are used for model selection and are not an unbiased final test.',
                       'No claim that rule cues are calibrated confidence.'],
        'source_sha256': {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name('experiments.py'),
                         Path(__file__).with_name('classification.py'), Path(__file__).with_name('study.py'))},
    }
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'cv_splits.json', {
        'n_splits': len(splits), 'random_state': 42,
        'folds': [{'train_ids': [train[i]['question_id'] for i in tr],
                   'validation_ids': [train[i]['question_id'] for i in va],
                   'train_groups': sorted({train[i]['group'] for i in tr}),
                   'validation_groups': sorted({train[i]['group'] for i in va})} for tr, va in splits],
    })
    cv, oof, full_models = {}, {}, {}
    configs = {}

    def evaluate_lr(mode, c):
        key = f'lr_{mode}_C{c:g}'
        if key in cv:
            return key
        rows = feature_rows(dataset, 'train', mode)
        predictions = [None] * len(rows)
        for tr, va in splits:
            model = fit_classifier([rows[i] for i in tr], c=c)
            guesses = model.predict([rows[i]['text'] for i in va])
            for i, guess in zip(va, guesses):
                predictions[int(i)] = str(guess)
        cv[key] = summarize_cv(rows, predictions, splits)
        oof[key] = predictions
        configs[key] = policy({'feature_mode': mode, 'c': c})
        return key

    b, c = evaluate_lr('stem', 1.0), evaluate_lr('stem_options', 1.0)
    def rank(key):
        return (-cv[key]['fold_mean_macro_f1'], -cv[key]['pooled_oof']['macro_f1'])
    best_feature_key = min((b, c), key=lambda k: (*rank(k), k != b))
    best_mode = configs[best_feature_key]['feature_mode']
    tuned = [evaluate_lr(best_mode, value) for value in (0.5, 1.0, 2.0)]
    c_preference = {1.0: 0, .5: 1, 2.0: 2}
    tuned_key = min(tuned, key=lambda k: (*rank(k), c_preference[configs[k]['c']]))
    rule_guesses = [decision(questions[r['question_id']]['stem'], None, 'rules')['predicted_skill'] for r in train]
    hybrid_guesses = [decision(questions[r['question_id']]['stem'], guess, 'hybrid')['predicted_skill']
                      for r, guess in zip(train, oof[tuned_key])]
    cv['A_rules'] = summarize_cv(train, rule_guesses, splits)
    cv['D_hybrid'] = summarize_cv(train, hybrid_guesses, splits)
    oof['A_rules'], oof['D_hybrid'] = rule_guesses, hybrid_guesses
    configs['A_rules'] = policy({**configs[tuned_key], 'strategy': 'rules'})
    configs['D_hybrid'] = policy({**configs[tuned_key], 'strategy': 'hybrid'})
    comparison_ids = {'A': 'A_rules', 'B': b, 'C': c, 'tuned_LR': tuned_key, 'D': 'D_hybrid'}
    candidates = list(dict.fromkeys(comparison_ids.values()))
    selected = min(candidates, key=lambda k: (*rank(k), candidates.index(k)))
    selection = {
        'dataset_sha256': fingerprint(dataset), 'classifier_config': configs[selected],
        'selected_method': selected, 'best_lr': tuned_key, 'best_feature': best_mode,
        'selection_basis': 'Training-only grouped CV; configuration frozen before validation predictions.',
        'comparison_ids': comparison_ids, 'protocol_sha256': digest(output / 'protocol.json'),
        'cv_splits_sha256': digest(output / 'cv_splits.json'),
        'final_test_status': 'pending_annotation_and_final_evaluation',
    }
    write_json(output / 'selection.json', selection)
    (output / 'selection.sha256').write_text(digest(output / 'selection.json') + '\n', encoding='ascii')
    # The selection is already immutable before producing validation metrics.
    for key, config in configs.items():
        if config['strategy'] == 'logistic':
            full_models[key] = fit_classifier(feature_rows(dataset, 'train', config['feature_mode']), c=config['c'])
    reports, predictions = {}, {}
    actual = [r['label'] for r in val]
    for key in candidates:
        config = configs[key]
        underlying = full_models.get(key, full_models[tuned_key])
        rows = feature_rows(dataset, 'validation', config['feature_mode'])
        decisions = full_predictions(underlying, rows, questions, config['strategy'])
        guessed = [d['predicted_skill'] for d in decisions]
        scores = underlying.predict_proba([r['text'] for r in rows])
        predictions[key] = [{
            'question_id': row['question_id'], 'passage_id': questions[row['question_id']]['passage_id'],
            'group': row['group'], 'exam_type': passages[questions[row['question_id']]['passage_id']]['exam_type'],
            'actual': row['label'], **d,
            'model_reference_scores': dict(zip(underlying.classes_.tolist(), map(float, probability))),
        } for row, d, probability in zip(rows, decisions, scores)]
        reports[key] = {
            **metrics(actual, guessed),
            'by_exam': {exam: metrics(
                [r['actual'] for r in predictions[key] if r['exam_type'] == exam],
                [r['predicted_skill'] for r in predictions[key] if r['exam_type'] == exam])
                for exam in ('cet4', 'cet6', 'kaoyan')},
        }
    bundle_info = save_bundle(dataset, output / 'selected_model', configs[selected])
    components, _ = load_bundle(dataset, output / 'selected_model')
    loaded = Study(dataset, bundle=components)
    bundle_matches = all(loaded.classification(r['question_id'])['predicted_skill'] == r['predicted_skill']
                         for r in predictions[selected])
    if not bundle_matches:
        raise DataError('Saved model predictions differ from experiment')
    if digest(DEFAULT_MANIFEST) != holdout_hash:
        raise DataError('Final holdout changed during comparison')
    result = {
        'dataset': summary, 'purpose': 'development_selection_and_validation',
        'annotation_provenance': dataset['annotation_provenance_details'],
        'protocol_sha256': digest(output / 'protocol.json'), 'cv_n_splits': len(splits),
        'comparison_ids': comparison_ids, 'classifier_configurations': configs,
        'cv': cv, 'validation': reports, 'selection': selection,
        'selected_bundle': bundle_info, 'saved_bundle_matches_validation_predictions': bundle_matches,
        'final_holdout_unchanged': True, 'final_test_evaluated': False,
    }
    write_json(output / 'metrics.json', result)
    write_json(output / 'validation_predictions.json', predictions)
    write_json(output / 'cv_predictions.json', {
        key: [{'question_id': row['question_id'], 'actual': row['label'], 'predicted': guess}
              for row, guess in zip(train, guesses)] for key, guesses in oof.items()})
    errors = [
        {**row, 'method': key, 'annotation_rationale': labels[row['question_id']]['rationale'],
         'annotation_review_issue': labels[row['question_id']]['review_issue']}
        for key, rows in predictions.items() for row in rows if row['actual'] != row['predicted_skill']
    ]
    write_json(output / 'errors.json', errors)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=PRIVATE / 'dataset_v2.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.dataset, args.output)
    except (DataError, OSError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps({
        'output': str(args.output), 'cv_n_splits': result['cv_n_splits'],
        'best_feature': result['selection']['best_feature'], 'best_lr': result['selection']['best_lr'],
        'selected_method': result['selection']['selected_method'],
        'comparison': {label: {'cv_macro_f1': result['cv'][key]['fold_mean_macro_f1'],
                             'validation_macro_f1': result['validation'][key]['macro_f1'],
                             'validation_accuracy': result['validation'][key]['accuracy']}
                       for label, key in result['comparison_ids'].items()},
        'final_test_evaluated': False,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
