"""Reproducible engineering comparison using development material only."""
import argparse
from copy import deepcopy
from collections import Counter
from pathlib import Path

from sklearn.dummy import DummyClassifier

from .checkpoint import digest, write_json
from .classification import decision
from .classifier_comparison import folds_for, metrics, summarize_cv
from .data import DataError, fingerprint, read_json, validate
from .experiments import feature_rows, fit_classifier
from .holdout import DEFAULT_MANIFEST, assert_development_safe
from .model_bundle import load_bundle, save_bundle
from .optimization import comparison_rows, summarize, write_pair_packet
from .operations import VERSION, operation_hint
from .study import Study

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/private/development_v2/dataset_v2.json'
PROTOCOL = ROOT / 'annotations/progressive_v1/protocol.json'


def compare_classification(dataset, output):
    train = feature_rows(dataset, 'train', 'stem')
    valid = feature_rows(dataset, 'validation', 'stem')
    splits, attempts = folds_for(train)
    names = ('majority', 'rules', 'word_lr', 'rules_fallback')
    oof = {name: [None] * len(train) for name in names}
    for tr, va in splits:
        fitted = fit_classifier([train[i] for i in tr], c=1)
        dummy = DummyClassifier(strategy='most_frequent').fit([[0]] * len(tr), [train[i]['label'] for i in tr])
        guesses = fitted.predict([train[i]['text'] for i in va])
        majority = dummy.predict([[0]] * len(va))
        for i, guess, common in zip(va, guesses, majority):
            oof['majority'][int(i)] = str(common)
            oof['word_lr'][int(i)] = str(guess)
            for name, strategy in (('rules', 'rules'), ('rules_fallback', 'rules_fallback')):
                oof[name][int(i)] = decision(train[i]['text'], guess, strategy)['predicted_skill']
    cv = {name: summarize_cv(train, values, splits) for name, values in oof.items()}
    best = max(names, key=lambda n: cv[n]['fold_mean_macro_f1'])
    write_json(output / 'classifier-selection.json', {
        'cv_best': best, 'operational_policy': 'rules_fallback',
        'reason': 'Explicit cues or a model candidate; unmatched rules never assert detail by default. Always confirm.',
        'automatic_acceptance_enabled': False, 'superior_accuracy_claimed': False})
    fitted = fit_classifier(train, c=1)
    dummy = DummyClassifier(strategy='most_frequent').fit([[0]] * len(train), [r['label'] for r in train])
    model_guesses = fitted.predict([r['text'] for r in valid])
    predictions = {'majority': dummy.predict([[0]] * len(valid)).tolist(), 'word_lr': model_guesses.tolist()}
    for name in ('rules', 'rules_fallback'):
        predictions[name] = [decision(r['text'], g, name)['predicted_skill'] for r, g in zip(valid, model_guesses)]
    exams = {p['passage_id']: p['exam_type'] for p in dataset['passages']}
    qexam = {q['question_id']: exams[q['passage_id']] for q in dataset['questions']}
    actual = [r['label'] for r in valid]
    reports = {}
    for name, values in predictions.items():
        reports[name] = metrics(actual, values)
        reports[name]['by_exam'] = {exam: metrics(
            [a for a, r in zip(actual, valid) if qexam[r['question_id']] == exam],
            [v for v, r in zip(values, valid) if qexam[r['question_id']] == exam]) for exam in sorted(set(qexam.values()))}
    write_json(output / 'cv-splits.json', {'attempts': attempts, 'folds': [
        {'train_ids': [train[i]['question_id'] for i in tr], 'valid_ids': [train[i]['question_id'] for i in va],
         'train_groups': sorted({train[i]['group'] for i in tr}), 'valid_groups': sorted({train[i]['group'] for i in va})}
        for tr, va in splits]})
    write_json(output / 'classifier-predictions.json', {
        'oof': {name: [{'question_id': r['question_id'], 'actual': r['label'], 'predicted': g}
                       for r, g in zip(train, values)] for name, values in oof.items()},
        'validation': {name: [{'question_id': r['question_id'], 'actual': r['label'], 'predicted': g}
                              for r, g in zip(valid, values)] for name, values in predictions.items()}})
    return {'cv': cv, 'validation': reports, 'cv_best': best,
            'warning': 'Previously examined development labels; no independent final-performance claim.'}


def retrieval_comparison(old, new, dataset, ids):
    annotations = {a['question_id']: a for a in dataset['annotations']}
    configs = {'legacy': (old, old.workflow_config['retrieval']),
               'scope_aware': (new, new.workflow_config['retrieval']),
               'weighted_options': (new, {**new.workflow_config['retrieval'], 'query_mode': 'weighted', 'option_weight': .25})}
    from .workflow import retrieve
    reports, predictions = {}, {}
    for name, (study, config) in configs.items():
        rows = []
        for key in ids:
            label = annotations[key]
            result = retrieve(study, key, label['primary_skill'], config)
            paras = [p['paragraph_id'] for p in result['paragraphs']]
            rows.append({'question_id': key, 'evidence_type': label['evidence_type'], 'status': result['status'],
                         'paragraphs': paras, 'hit_at_1': bool(set(paras[:1]) & set(label['evidence_paragraph_ids'])),
                         'hit_at_2': bool(set(paras[:2]) & set(label['evidence_paragraph_ids']))})
        local = [r for r in rows if r['evidence_type'] == 'local']
        global_rows = [r for r in rows if r['evidence_type'] == 'global']
        reports[name] = {'local_count': len(local),
                         'hit_at_1': sum(r['hit_at_1'] for r in local) / len(local) if local else None,
                         'hit_at_2': sum(r['hit_at_2'] for r in local) / len(local) if local else None,
                         'global_count': len(global_rows),
                         'global_scope_correct': sum(r['status'] == 'global' for r in global_rows),
                         'confirmation': 'AI reference skill simulates ideal confirmation, not actual user behavior'}
        predictions[name] = rows
    return reports, predictions


def run(dataset_path, output, review_output):
    dataset_path, output, review_output = Path(dataset_path).resolve(), Path(output).resolve(), Path(review_output).resolve()
    if output.exists() or review_output.exists():
        raise DataError('Use new experiment and review directories')
    dataset = read_json(dataset_path)
    validate(dataset)
    assert_development_safe(dataset, forbid_test=True)
    if any(p['split'] == 'test' for p in dataset['passages']):
        raise DataError('Only train/validation development data are accepted')
    holdout_sha = digest(DEFAULT_MANIFEST)
    output.mkdir(parents=True, exist_ok=False)
    protocol = read_json(PROTOCOL)
    write_json(output / 'protocol.json', {**protocol, 'dataset_sha256': fingerprint(dataset),
               'dataset_file_sha256': digest(dataset_path), 'old_holdout_manifest_sha256': holdout_sha,
               'source_sha256': {name: digest(ROOT / 'cet_reading' / name) for name in
                                ('progressive.py', 'workflow.py', 'classification.py', 'operations.py', 'study.py')}})
    classifier = compare_classification(dataset, output)
    components, _ = load_bundle(dataset, ROOT / 'artifacts/workflow-active-v1')
    old = Study(dataset, bundle=components)
    workflow_config = deepcopy(old.workflow_config)
    workflow_config['version'] = 'reading-progressive-v1'
    workflow_config['confirmation']['always_confirm'] = True
    workflow_config['retrieval']['scope_aware'] = True
    workflow_config['recommendation']['exclude_same_paper'] = True
    classifier_config = {**old.classifier_config, 'strategy': 'rules_fallback'}
    new = Study(dataset, classifier_config=classifier_config, workflow_config=workflow_config)
    valid_ids = [r['question_id'] for r in feature_rows(dataset, 'validation', 'stem')]
    train_ids = [r['question_id'] for r in feature_rows(dataset, 'train', 'stem')]
    labels = {a['question_id']: a['primary_skill'] for a in dataset['annotations']}
    retrieval, retrieval_rows = retrieval_comparison(old, new, dataset, valid_ids)
    config = workflow_config['recommendation']
    candidates = {
        'similarity': {**config, 'method': 'similarity'}, 'fallback_soft': config,
        'action_soft': {**config, 'method': 'action_soft', 'operation_weight': .25},
        'action_without_model': {**config, 'method': 'action_soft', 'operation_weight': .25, 'use_model_signal': False}}
    rec_reports = {}
    for pool_name, pool in (('validation', valid_ids), ('train_candidates', train_ids)):
        predictions, audit = comparison_rows(new, labels, valid_ids, pool, candidates)
        legacy, _ = comparison_rows(old, labels, valid_ids, pool, {'legacy_deployed': old.workflow_config['recommendation']})
        predictions.update(legacy)
        write_json(output / f'recommendations-{pool_name}.json', predictions)
        write_json(output / f'candidate-pool-{pool_name}.json', audit)
        rec_reports[pool_name] = {name: summarize(rows) for name, rows in predictions.items()}
        rec_reports[pool_name]['candidate_training_overlap'] = pool_name == 'train_candidates'
        rec_reports[pool_name]['interpretation'] = (
            'Known-library scenario: candidates participated in fitting; high same-skill proxy is not unseen-candidate generalization.'
            if pool_name == 'train_candidates' else 'Development diagnostic against AI skill equality; strict human relevance pending.')
        packet = review_output / pool_name
        pair_count = write_pair_packet(packet, new, predictions)
        instructions = read_json(packet / 'materials.json')
        instructions['instructions'] = ('Blind human review: related only if the candidate trains the same primary skill '
                                        'and compatible solving operation. Distinguish paragraph from whole-passage main idea. '
                                        'Do not use topic similarity alone. Methods, ranks and model hints are hidden.')
        write_json(packet / 'materials.json', instructions)
        blank = read_json(packet / 'pairs.blank.json')
        blank.update(provenance='human_reviewed', human_review_completed=False)
        write_json(packet / 'pairs.blank.json', blank)
        rec_reports[pool_name]['distinct_pairs_to_review'] = pair_count
    model = save_bundle(dataset, output / 'model', classifier_config, workflow_config)
    write_json(output / 'selection.json', {'dataset_sha256': fingerprint(dataset), 'classifier_config': classifier_config,
               'workflow_config': workflow_config, 'recommendation': 'soft',
               'action_ranking_status': 'candidate_pending_strict_human_review',
               'reason': 'Deploy uncertainty and scope corrections, retain soft ranking. No claim of metric improvement.'})
    write_json(output / 'retrieval-predictions.json', retrieval_rows)
    report = {'dataset_sha256': fingerprint(dataset), 'classifier': classifier, 'retrieval': retrieval,
              'recommendation_proxy': rec_reports, 'model_version': model['version'],
              'training_questions': model['training_questions'],
              'annotation_sources': dict(Counter(a['provenance'] for a in dataset['annotations'])),
              'operation_hints_version': VERSION, 'independent_human_review_completed': False,
              'new_final_test_evaluated': False, 'old_holdout_manifest_unchanged': digest(DEFAULT_MANIFEST) == holdout_sha,
              'action_ranking_promoted': False, 'previous_results_preserved': True}
    write_json(output / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review-output', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.dataset, args.output, args.review_output)
        print({'model_version': report['model_version'], 'cv_best': report['classifier']['cv_best'],
               'new_final_test_evaluated': False, 'human_review': 'pending'})
    except (DataError, OSError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
