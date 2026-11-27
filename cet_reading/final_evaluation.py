"""Freeze inputs, evaluate the human-labeled holdout, and score blinded pairs."""
import argparse
from pathlib import Path

from .checkpoint import digest, write_json
from .classifier_comparison import metrics
from .data import DataError, SKILLS, read_json
from .holdout import DEFAULT_MANIFEST, assert_development_safe, load_manifest
from .model_bundle import load_bundle
from .optimization import comparison_rows, summarize, write_pair_packet
from .review_packets import holdout_materials, validate_labels
from .study import Study

SOURCE = Path(__file__).resolve().parent
SOURCES = ('classification.py', 'baseline.py', 'study.py', 'workflow.py', 'model_bundle.py',
           'optimization.py', 'review_packets.py', 'final_evaluation.py', 'operations.py', 'holdout.py')


def binding(dataset_path, model_dir, manifest_path=DEFAULT_MANIFEST):
    return {'dataset_sha256': digest(dataset_path), 'holdout_sha256': digest(manifest_path),
            'model_manifest_sha256': digest(model_dir / 'manifest.json'),
            'model_sha256': digest(model_dir / 'model.joblib'),
            'source_sha256': {name: digest(SOURCE / name) for name in SOURCES}}


def freeze(dataset_path, model_dir, output):
    manifest = load_manifest()
    dataset = read_json(dataset_path)
    assert_development_safe(dataset, forbid_test=True)
    _, info = load_bundle(dataset, model_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'freeze.json', {'binding': binding(dataset_path, model_dir),
               'candidate_pool': 'All source-eligible and human-confirmed usable holdout questions. '
                                 'Exclude same paper, article and duplicates. No look-up of skill labels at ranking.',
               'candidate_ids': sorted(key for p in manifest['passages'] for key in p['question_ids']),
               'model_version': info['version'],
               'pair_comparison': ['similarity', 'frozen_policy']})
    (output / 'freeze.sha256').write_text(digest(output / 'freeze.json') + '\n', encoding='ascii')


def evaluate_labeled(dataset, bundle, passages, questions, review):
    rows = validate_labels(review, passages, questions, complete=True)
    valid = [q for q in questions if rows[q['question_id']]['usable']]
    if not valid:
        raise DataError('No usable final questions')
    study = Study(dataset, catalog=(passages, valid), bundle=bundle)
    labels = {q['question_id']: rows[q['question_id']]['primary_skill'] for q in valid}
    ids = list(labels)
    preds = {}
    for key in ids:
        label = rows[key]
        classification = study.classification(key)
        evidence = study.evidence(key, labels[key])
        predicted_evidence = study.evidence(key, classification['predicted_skill'])
        preds[key] = {'label': labels[key], 'classification': classification, 'evidence_type': label['evidence_type'],
                      'evidence_gold': label['evidence_paragraph_ids'],
                      'confirmed_status': evidence['status'], 'suggested_status': predicted_evidence['status'],
                      'confirmed_paragraphs': [p['paragraph_id'] for p in evidence['paragraphs']],
                      'suggested_paragraphs': [p['paragraph_id'] for p in predicted_evidence['paragraphs']]}
    local = [p for p in preds.values() if p['evidence_type'] == 'local']

    def hits(field, k):
        return sum(bool(set(x['evidence_gold']) & set(x[field][:k])) for x in local) / len(local) if local else None

    config = study.workflow_config['recommendation']
    rec, pool = comparison_rows(study, labels, ids, ids, {
        'similarity': {**config, 'method': 'similarity'}, 'frozen_policy': config,
    })
    report = {
        'sample_count': len(questions), 'usable': len(valid), 'excluded': [
            {'question_id': key, 'note': row['note']} for key, row in rows.items() if not row['usable']],
        'classification': metrics([labels[k] for k in ids], [preds[k]['classification']['predicted_skill'] for k in ids]),
        'needs_confirmation': sum(p['classification']['needs_confirmation'] for p in preds.values()) / len(ids),
        'local_evidence': {'count': len(local), 'confirmed_hit_at_1': hits('confirmed_paragraphs', 1),
                           'confirmed_hit_at_2': hits('confirmed_paragraphs', 2),
                           'suggested_hit_at_1': hits('suggested_paragraphs', 1),
                           'suggested_hit_at_2': hits('suggested_paragraphs', 2),
                           'wrong_confirmed': [key for key, p in preds.items() if p['evidence_type'] == 'local'
                                               and not set(p['evidence_gold']) & set(p['confirmed_paragraphs'][:2])]},
        'recommendation_same_skill': {name: summarize(values) for name, values in rec.items()},
        'recommendation_blind_pair_review': 'pending',
        'confirmation_input': 'human reference skill used to simulate a correct user confirmation',
        'classification_errors': [key for key, p in preds.items() if p['label'] != p['classification']['predicted_skill']],
    }
    return report, preds, rec, pool, study


def evaluate(dataset_path, model_dir, frozen, labels_path, output):
    freeze_path = frozen / 'freeze.json'
    freeze_sha = digest(freeze_path)
    if freeze_sha != (frozen / 'freeze.sha256').read_text(encoding='ascii').strip():
        raise DataError('Freeze record checksum mismatch')
    freeze_info = read_json(freeze_path)
    if freeze_info['binding'] != binding(dataset_path, model_dir):
        raise DataError('Frozen dataset, holdout, code or model changed')
    if output.exists():
        raise DataError('Choose a fresh results directory; previous runs are preserved')
    review = read_json(labels_path)
    from .human_review import require_human
    require_human(review)
    passages, questions = holdout_materials()
    if sorted(q['question_id'] for q in questions) != freeze_info['candidate_ids']:
        raise DataError('Final candidate IDs differ from the freeze record')
    # Check all labels before creating the holdout inference catalog.
    validate_labels(review, passages, questions, complete=True)
    dataset = read_json(dataset_path)
    bundle, _ = load_bundle(dataset, model_dir)
    report, preds, rec, pool, study = evaluate_labeled(dataset, bundle, passages, questions, review)
    output.mkdir(parents=True, exist_ok=False)
    report.update(labels_sha256=digest(labels_path), freeze_sha256=freeze_sha,
                  frozen_inputs=freeze_info['binding'],
                  recommendation_pairs_to_review=write_pair_packet(output / 'blind-review', study, rec))
    write_json(output / 'metrics.json', report)
    write_json(output / 'predictions.json', preds)
    write_json(output / 'recommendation.json', rec)
    write_json(output / 'candidate-pool.json', pool)


def score_pairs(predictions_path, review_path, output):
    if output.exists():
        raise DataError('Choose a fresh pair results file')
    rec = read_json(predictions_path)
    review = read_json(review_path)
    expected = {(r['question_id'], cid) for rows in rec.values() for r in rows for cid in r['ids']}
    if not isinstance(review, dict) or not str(review.get('reviewer') or '').strip():
        raise DataError('Provide the actual human reviewer name or identifier')
    judged = {}
    for row in review['pairs']:
        key = row['query_id'], row['candidate_id']
        if key in judged or type(row.get('relevant')) is not bool:
            raise DataError('Duplicate or incomplete pair judgment')
        judged[key] = row['relevant']
    if judged.keys() != expected:
        raise DataError('Pair judgments must cover every distinct displayed pair exactly once')
    results = {name: summarize([{**r, 'relevant': [judged[r['question_id'], cid] for cid in r['ids']]}
                                for r in rows]) for name, rows in rec.items()}
    write_json(output, {'review_sha256': digest(review_path), 'predictions_sha256': digest(predictions_path),
                        'methods': results, 'reviewed_pairs': len(judged),
                        'provenance': review.get('provenance', 'unverified_reviewer'),
                        'human_review_completed': (review.get('provenance') == 'human_reviewed'
                                                   and review.get('human_review_completed') is True)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='action', required=True)
    for action in ('freeze', 'evaluate'):
        sub = subs.add_parser(action)
        for key in ('dataset', 'model', 'output'):
            sub.add_argument('--' + key, type=Path, required=True)
        if action == 'evaluate':
            sub.add_argument('--freeze', type=Path, required=True)
            sub.add_argument('--labels', type=Path, required=True)
    sub = subs.add_parser('score-pairs')
    for key in ('predictions', 'review', 'output'):
        sub.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    try:
        if a.action == 'freeze':
            freeze(a.dataset, a.model, a.output)
        elif a.action == 'evaluate':
            evaluate(a.dataset, a.model, a.freeze, a.labels, a.output)
        else:
            score_pairs(a.predictions, a.review, a.output)
    except (DataError, OSError, KeyError, TypeError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
