"""Evaluate confirmation, evidence and recommendation on frozen development validation."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from .checkpoint import digest, write_json
from .data import DataError, SKILLS, fingerprint, model_rows, read_json
from .development_data import PRIVATE
from .holdout import DEFAULT_MANIFEST, assert_development_safe
from .model_bundle import load_bundle, save_bundle
from .study import Study
from .workflow import confidence, recommendations, retrieve
from .upstream import ROOT


def rec_summary(rows):
    returned = sum(len(r['ids']) for r in rows)
    relevant = sum(sum(r['relevant']) for r in rows)
    return {
        'queries': len(rows), 'precision_at_3': mean(sum(r['relevant']) / 3 for r in rows),
        'coverage': mean(bool(r['ids']) for r in rows), 'full_three_coverage': mean(len(r['ids']) == 3 for r in rows),
        'returned_items': returned, 'relevant_items': relevant,
        'precision_given_output': relevant / returned if returned else None,
        'by_skill': {skill: {'queries': len(sub), 'precision_at_3': mean(sum(r['relevant']) / 3 for r in sub),
                    'coverage': mean(bool(r['ids']) for r in sub)} for skill in SKILLS
                    if (sub := [r for r in rows if r['skill'] == skill])},
    }


def run(output):
    output = Path(output)
    if output.exists():
        raise DataError('Use a new workflow experiment output directory')
    dataset = read_json(PRIVATE / 'dataset_v2.json')
    assert_development_safe(dataset, forbid_test=True)
    components, info = load_bundle(dataset, ROOT / 'artifacts/classifier-comparison-v1/selected_model')
    study = Study(dataset, bundle=components)
    annotations = {a['question_id']: a for a in dataset['annotations']}
    rows = model_rows(dataset, 'validation')
    ids = [r['question_id'] for r in rows]
    gold = {r['question_id']: r['label'] for r in rows}
    holdout_hash = digest(DEFAULT_MANIFEST)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        'purpose': 'Development policy selection; optimistic selection metrics, not final test',
        'dataset_sha256': fingerprint(dataset), 'classifier_version': info['version'],
        'classifier_policy': study.classifier_config, 'validation_ids': ids,
        'threshold_grid': {'minimum_score': [.4, .5, .6], 'minimum_gap': [.05, .15]},
        'confirmation_selection': 'Observed accuracy >=0.90 and at least10 accepted; maximize coverage then accuracy; otherwise request all confirmations.',
        'retrieval': 'word_overlap/tfidf x stem/stem_options; then explicit-reference routing over best base. Select Hit@2 then Hit@1.',
        'recommendation': {'queries_and_candidates': 'same frozen40 validation questions, candidates from different article/group',
                           'methods': ['similarity', 'legacy_hard', 'soft_w0.3', 'soft_w0.5', 'soft_w0.7'],
                           'soft_compatibility': '0.5 x predicted-skill-match + 0.5 x uncalibrated LR target score (not probability)',
                           'minimum_similarity_for_mismatched_skill': .1, 'minimum_ranking_score': .1,
                           'selection': 'P@3, then coverage, then precision_given_output; ties keep simpler earlier method',
                           'relevance': 'AI skill-label equality proxy, not independent pairwise human review'},
        'no_final_test_evaluation': True, 'final_holdout_sha256': holdout_hash,
        'source_sha256': {'workflow.py': digest(Path(__file__).with_name('workflow.py')),
                          'workflow_experiment.py': digest(Path(__file__))},
    }
    write_json(output / 'protocol.json', protocol)
    predictions = {key: study.classification(key) for key in ids}
    threshold_rows = []
    for score in (.4, .5, .6):
        for gap in (.05, .15):
            config = {'minimum_score': score, 'minimum_gap': gap}
            accepted = []
            for key in ids:
                p = predictions[key]
                ranked = sorted(p['scores'].items(), key=lambda x: (-x[1], x[0]))
                if confidence(p, ranked, config)[0]:
                    accepted.append(key)
            threshold_rows.append({
                'config': config, 'accepted_ids': accepted, 'accepted_count': len(accepted),
                'automatic_coverage': len(accepted) / len(ids), 'confirmation_rate': 1 - len(accepted) / len(ids),
                'accepted_accuracy': mean(predictions[k]['predicted_skill'] == gold[k] for k in accepted) if accepted else None,
            })
    qualified = [r for r in threshold_rows if r['accepted_count'] >= 10 and r['accepted_accuracy'] >= .9]
    threshold = max(qualified, key=lambda r: (r['automatic_coverage'], r['accepted_accuracy'], r['config']['minimum_score'],
                                            r['config']['minimum_gap'])) if qualified else None
    confirmation_config = threshold['config'] if threshold else {'minimum_score': .6, 'minimum_gap': .15, 'always_confirm': True}
    local_ids = [key for key in ids if annotations[key]['evidence_type'] == 'local']
    retrieval_reports, retrieval_predictions = {}, {}

    def evidence_run(name, config):
        detail = []
        for key in local_ids:
            result = retrieve(study, key, gold[key], config)
            expected = annotations[key]['evidence_paragraph_ids']
            predicted = [p['paragraph_id'] for p in result['paragraphs']]
            routed = retrieve(study, key, predictions[key]['predicted_skill'], config)
            detail.append({'question_id': key, 'gold': expected, 'predicted': predicted,
                           'method': result['method'], 'hit_at_1': bool(set(expected) & set(predicted[:1])),
                           'hit_at_2': bool(set(expected) & set(predicted[:2])),
                           'unconfirmed_predicted_skill_hit_at_2': bool(set(expected) & {p['paragraph_id'] for p in routed['paragraphs']})})
        retrieval_predictions[name] = detail
        retrieval_reports[name] = {
            'config': config, 'queries': len(detail), 'excluded_global_or_unavailable': len(ids) - len(detail),
            'hit_at_1': mean(r['hit_at_1'] for r in detail), 'hit_at_2': mean(r['hit_at_2'] for r in detail),
            'predicted_skill_hit_at_2': mean(r['unconfirmed_predicted_skill_hit_at_2'] for r in detail),
            'misses_at_2': [r['question_id'] for r in detail if not r['hit_at_2']],
        }
    for method in ('word_overlap', 'tfidf'):
        for mode in ('stem', 'stem_options'):
            evidence_run(f'{method}_{mode}', {'method': method, 'query_mode': mode, 'use_references': False})
    best_base = max(retrieval_reports, key=lambda k: (retrieval_reports[k]['hit_at_2'], retrieval_reports[k]['hit_at_1']))
    evidence_run('reference_then_best', {**retrieval_reports[best_base]['config'], 'use_references': True})
    best_evidence = max(retrieval_reports, key=lambda k: (retrieval_reports[k]['hit_at_2'], retrieval_reports[k]['hit_at_1']))
    rec_reports, rec_predictions = {}, {}
    candidate_pool_seen = set(study.questions) - set(ids)
    methods = [('similarity', 0), ('legacy_hard', .7)] + [(f'soft_w{weight}', weight) for weight in (.3, .5, .7)]
    for name, weight in methods:
        config = {'method': 'soft' if name.startswith('soft') else name, 'skill_weight': weight,
                  'minimum_similarity': .1, 'minimum_score': .1}
        detail = []
        for key in ids:
            candidates, meta = recommendations(study, key, gold[key], candidate_pool_seen, config)
            relevant_groups = {study.passages[study.questions[c]['passage_id']]['duplicate_group_id'] for c in ids
                if gold[c] == gold[key] and study.passages[study.questions[c]['passage_id']]['duplicate_group_id']
                != study.passages[study.questions[key]['passage_id']]['duplicate_group_id']}
            detail.append({'question_id': key, 'skill': gold[key], 'ids': [q['question_id'] for q in candidates],
                           'relevant': [gold[q['question_id']] == gold[key] for q in candidates],
                           'oracle_ceiling_at_3': min(3, len(relevant_groups)) / 3,
                           'candidates': candidates, 'meta': meta})
        rec_predictions[name] = detail
        rec_reports[name] = {**rec_summary(detail), 'config': config,
                             'oracle_ceiling_at_3': mean(r['oracle_ceiling_at_3'] for r in detail)}
    best_rec = max(rec_reports, key=lambda k: (rec_reports[k]['precision_at_3'], rec_reports[k]['coverage'],
                                              rec_reports[k]['precision_given_output'] or 0))
    config = {'version': 'reading-workflow-v1', 'confirmation': confirmation_config,
              'retrieval': retrieval_reports[best_evidence]['config'], 'recommendation': rec_reports[best_rec]['config']}
    write_json(output / 'selection.json', {'dataset_sha256': fingerprint(dataset), 'workflow_config': config,
                                          'retrieval_method': best_evidence, 'recommendation_method': best_rec})
    (output / 'selection.sha256').write_text(digest(output / 'selection.json') + '\n', encoding='ascii')
    bundle = save_bundle(dataset, output / 'model', study.classifier_config, config)
    report = {
        'protocol_sha256': digest(output / 'protocol.json'), 'dataset_sha256': fingerprint(dataset),
        'confirmation': {'legacy_selected_rules': {'automatic_coverage': 0, 'confirmation_rate': 1, 'accepted_accuracy': None},
                         'grid': threshold_rows, 'selected': threshold, 'selected_config': confirmation_config,
                         'warning': 'Validation-selected observed accuracy; not calibrated confidence or a guarantee.'},
        'retrieval': retrieval_reports, 'selected_retrieval': best_evidence,
        'recommendation': rec_reports, 'selected_recommendation': best_rec,
        'recommendation_relevance': 'AI skill-match proxy; independent semantic/pair review pending',
        'workflow_config': config, 'bundle': bundle, 'final_test_evaluated': False,
        'final_holdout_unchanged': digest(DEFAULT_MANIFEST) == holdout_hash,
        'validation_selection_bias': 'All three policies selected on this development validation set; metrics are optimistic selection results.',
    }
    write_json(output / 'metrics.json', report)
    write_json(output / 'retrieval_predictions.json', retrieval_predictions)
    write_json(output / 'recommendation_predictions.json', rec_predictions)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.output)
    except (DataError, OSError) as exc:
        parser.exit(2, f'{exc}\n')
    print({'confirmation': result['confirmation']['selected'], 'retrieval': result['selected_retrieval'],
           'recommendation': result['selected_recommendation']})
