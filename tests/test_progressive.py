"""Regression tests for uncertainty, evidence scope, ranking isolation and release identity."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sklearn.feature_extraction.text import TfidfVectorizer

from cet_reading.checkpoint import write_json
from cet_reading.classification import decision
from cet_reading.data import DataError, read_json
from cet_reading.demo import CONFIG, DATASET
from cet_reading.human_review import agreement, prepare, reviewed_labels
from cet_reading.model_bundle import file_hash, load_bundle, save_bundle
from cet_reading.operations import compatible, operation_hint
from cet_reading.prospective import select_passages
from cet_reading.release import activate, create, current, inside
from cet_reading.study import Study
from cet_reading.workflow import recommendations, retrieve, validate_config
from cet_reading.holdout import assert_development_safe


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        self.data = read_json(DATASET)
        self.config = copy.deepcopy(CONFIG)
        self.config['retrieval']['scope_aware'] = True
        self.config['recommendation']['exclude_same_paper'] = True

    def test_rule_miss_is_provisional_model_candidate_not_automatic_detail(self):
        stem = 'What does the researcher observe?'
        result = decision(stem, 'inference', 'rules_fallback')
        self.assertEqual(result['predicted_skill'], 'inference')
        self.assertEqual(result['prediction_source'], 'model_fallback')
        self.assertEqual(decision(stem, 'inference', 'rules')['predicted_skill'], 'detail')
        q = copy.deepcopy(self.data['questions'][0])
        q['stem'] = stem
        config = copy.deepcopy(self.config)
        config['confirmation'].update(always_confirm=False, minimum_score=0, minimum_gap=0)
        study = Study(self.data, catalog=(self.data['passages'], [q]),
                      classifier_config={'strategy': 'rules_fallback', 'feature_mode': 'stem'}, workflow_config=config)
        result = study.analyze(q['question_id'], None, None, set())
        self.assertTrue(result['requires_confirmation'])
        self.assertFalse(result['recommendations'])
        self.assertTrue(any('未命中' in reason for reason in result['confirmation_reasons']))

    def test_main_idea_scope_and_invalid_reference_do_not_invent_a_global_answer(self):
        study = Study(self.data, workflow_config=self.config)
        key = study.question_ids[0]
        for stem, status, pid in [('What is the main idea of Para. 2?', 'candidates', 'p2'),
                                  ('What is the main idea of Para. 99?', 'unavailable', None),
                                  ('What is the main idea of this paragraph?', 'unavailable', None),
                                  ('What is the main idea of the passage?', 'global', None)]:
            study.questions[key]['stem'] = stem
            result = study.evidence(key, 'main_idea')
            self.assertEqual(result['status'], status, stem)
            self.assertEqual([p['paragraph_id'] for p in result['paragraphs']], [pid] if pid else [])
        study.questions[key]['stem'] = 'What is the main idea of Para. 2?'
        legacy = {**CONFIG['retrieval'], 'scope_aware': False}
        self.assertEqual(retrieve(study, key, 'main_idea', legacy)['status'], 'global')

    def test_guarded_baseline_preserves_raw_comparison_but_abstains_and_offers_model_candidates(self):
        q = copy.deepcopy(self.data['questions'][0])
        q['stem'] = 'What does the researcher observe?'
        config = copy.deepcopy(self.config)
        config['confirmation']['abstain_on_rule_miss'] = True
        study = Study(self.data, catalog=(self.data['passages'], [q]),
                      classifier_config={'strategy': 'rules', 'feature_mode': 'stem'}, workflow_config=config)
        pending = study.analyze(q['question_id'], None, None, set())
        self.assertEqual(pending['baseline_predicted_skill'], 'detail')
        self.assertEqual(pending['prediction_source'], 'rule_abstention')
        self.assertTrue(pending['requires_confirmation'])
        self.assertEqual(pending['confirmation_candidates'][0]['skill'], pending['model_predicted_skill'])
        self.assertFalse(pending['recommendations'])
        confirmed = study.analyze(q['question_id'], 'inference', None, set())
        self.assertEqual(confirmed['effective_skill'], 'inference')
        self.assertEqual(confirmed['predicted_skill'], pending['predicted_skill'])

    def test_weighted_options_reduce_distractor_influence(self):
        paragraphs = [{'paragraph_id': 'p1', 'text': 'orchard'},
                      {'paragraph_id': 'p2', 'text': 'banana tropical fruit'}]
        question = {'passage_id': 'p', 'stem': 'orchard', 'options': dict.fromkeys('ABCD', 'banana tropical fruit')}
        study = SimpleNamespace(questions={'q': question}, passages={'p': {'paragraphs': paragraphs}},
                                retriever=TfidfVectorizer().fit([p['text'] for p in paragraphs]))
        config = {'method': 'word_overlap', 'query_mode': 'stem_options', 'use_references': True}
        self.assertEqual(retrieve(study, 'q', 'detail', config)['paragraphs'][0]['paragraph_id'], 'p2')
        weighted = retrieve(study, 'q', 'detail', {**config, 'query_mode': 'weighted', 'option_weight': .1})
        self.assertEqual(weighted['paragraphs'][0]['paragraph_id'], 'p1')

    def test_operation_hints_are_conservative_and_scope_sensitive(self):
        unknown = operation_hint('What does the writer say?', 'detail')
        self.assertFalse(compatible(unknown, unknown))
        local = operation_hint('Main idea of paragraph 2?', 'main_idea')
        global_hint = operation_hint('Main idea of the passage?', 'main_idea')
        self.assertFalse(compatible(local, global_hint))
        self.assertFalse(local['human_verified'])

    def test_ranking_never_reads_candidate_gold_and_can_exclude_companion_articles(self):
        study = Study(self.data, classifier_config={'strategy': 'rules_fallback'}, workflow_config=self.config)
        key = 'demo-library-q2'
        config = {**self.config['recommendation'], 'method': 'action_soft', 'minimum_score': 0, 'minimum_similarity': 0}
        original, _ = recommendations(study, key, 'inference', set(), config)
        self.assertTrue(original)
        for q in study.questions.values():
            q['primary_skill'] = 'FAKE_GOLD'
            q['primary_operation'] = 'FAKE_ACTION'
            q['reference_explanation'] = 'FAKE_HIDDEN_EXPLANATION'
        self.assertEqual(original, recommendations(study, key, 'inference', set(), config)[0])
        candidate = original[0]['question_id']
        passage = copy.deepcopy(study.passages[study.questions[candidate]['passage_id']])
        source = study.questions[key]['passage_id'].split(':')[0]
        companion = source + ':reading2:companion'
        passage['passage_id'] = companion
        study.passages[companion] = passage
        study.questions[candidate]['passage_id'] = companion
        result, _ = recommendations(study, key, 'inference', set(), config)
        self.assertNotIn(candidate, [q['question_id'] for q in result])

    def test_invalid_experiment_weights_are_rejected(self):
        for section, field in [('retrieval', 'option_weight'), ('recommendation', 'operation_weight')]:
            for value in (-1, 2, float('nan'), True):
                config = copy.deepcopy(self.config)
                config[section][field] = value
                with self.assertRaises(DataError):
                    validate_config(config)

    def test_new_reservation_excludes_used_papers_and_duplicate_text_without_reading_labels(self):
        passages = [{'passage_id': f'{paper}:reading1:main', 'paragraphs': [{'text': text}]}
                    for paper, text in [('used', 'alpha beta gamma'), ('repeat', 'alpha beta gamma'),
                                        ('new', 'delta epsilon zeta')]]
        questions = [{'question_id': f'{p["passage_id"]}:{i}', 'passage_id': p['passage_id'],
                      'status': 'reviewed', 'reference_answer': 'A', 'options': {'A': 'yes'}}
                     for p in passages for i in range(5)]
        selected = select_passages(passages, questions, [passages[0]], {'used'}, 2)
        self.assertEqual([p['passage_id'] for p in selected], ['new:reading1:main'])

    def test_reservation_rejects_duplicate_of_a_companion_in_an_exposed_paper(self):
        passages = [{'passage_id': key, 'paragraphs': [{'text': text}]} for key, text in [
            ('used:reading1:main', 'alpha beta gamma'), ('used:reading2:main', 'delta epsilon zeta'),
            ('candidate:reading1:main', 'delta epsilon zeta'), ('candidate:reading2:main', 'fresh theta iota')]]
        questions = [{'question_id': f'{p["passage_id"]}:{i}', 'passage_id': p['passage_id'],
                      'status': 'reviewed', 'reference_answer': 'A', 'options': {'A': 'yes'}}
                     for p in passages for i in range(5)]
        selected = select_passages(passages, questions, [passages[0]], {'used'}, 1)
        self.assertEqual(selected, [])

    def test_release_checks_evidence_hashes_and_runtime_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data.json'
            write_json(data, self.data)
            model = root / 'model'
            save_bundle(self.data, model, workflow_config=self.config)
            evidence = root / 'evidence.json'
            write_json(evidence, {'human_review_completed': False})
            manifest = root / 'release.json'
            create(data, model, manifest, release_id='fixture', evaluations=[{'path': 'evidence.json', 'scope': 'software_fixture'}], root=root)
            activate(manifest, root)
            self.assertEqual(current(root)['release_id'], 'fixture')
            write_json(evidence, {'changed': True})
            with self.assertRaisesRegex(DataError, 'checksum mismatch'):
                current(root)
            with patch('cet_reading.model_bundle.file_hash', side_effect=lambda p: 'changed' if Path(p).name == 'operations.py' else file_hash(p)):
                with self.assertRaisesRegex(DataError, 'runtime source changed'):
                    load_bundle(self.data, model)
            with self.assertRaises(DataError):
                inside(root, '../outside.json')

    def test_prospective_articles_and_companion_papers_are_blocked_from_development(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'old.json'
            write_json(original, {'quarantined_passages': [], 'reserved_paper_keys': []})
            original.with_suffix('.sha256').write_text(file_hash(original), encoding='ascii')
            prospective = root / 'annotations/evaluation/prospective_v1.json'
            write_json(prospective, {'quarantined_passages': [
                {'passage_id': 'reserved:reading1:main', 'normalized_body_sha256': 'knownhash'}],
                'reserved_paper_keys': ['reserved']})
            prospective.with_suffix('.sha256').write_text(file_hash(prospective), encoding='ascii')
            with patch('cet_reading.holdout.ROOT', root), patch('cet_reading.holdout.DEFAULT_MANIFEST', original):
                article = {'passage_id': 'reserved:reading2:main', 'split': 'train',
                           'paragraphs': [{'text': 'new article in same paper'}]}
                with self.assertRaisesRegex(DataError, 'Frozen final-test article'):
                    assert_development_safe({'passages': [article]}, original)

    def test_blank_review_is_not_human_evidence_and_disagreements_remain_traceable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data.json'
            write_json(data, self.data)
            prepare(data, root / 'packet')
            blank = read_json(root / 'packet/reviewer-1.blank.json')
            self.assertTrue(all(row['primary_skill'] is None for row in blank['labels']))
            with self.assertRaisesRegex(DataError, 'incomplete'):
                reviewed_labels(blank, self.data)
            left = {'reviewer': 'fixture-1', 'provenance': 'human_reviewed', 'human_review_completed': True,
                    'labels': [{**a, 'usable': True, 'primary_operation': 'fact_result'} for a in self.data['annotations']]}
            right = copy.deepcopy(left)
            right['reviewer'] = 'fixture-2'
            right['labels'][0]['primary_operation'] = 'reason_purpose'
            write_json(root / 'left.json', left)
            write_json(root / 'right.json', right)
            report = agreement(data, root / 'left.json', root / 'right.json', root / 'agreement.json')
            self.assertEqual(len(report['disagreements']), 1)
            self.assertEqual(report['scores']['primary_skill']['agreement'], 1)
            self.assertFalse(report['adjudication_completed'])


if __name__ == '__main__':
    unittest.main()
