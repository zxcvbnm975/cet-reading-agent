"""Exercise final scoring with authored data without touching the reserved questions."""
import tempfile
import unittest
from pathlib import Path

from cet_reading.checkpoint import write_json
from cet_reading.data import DataError, read_json
from cet_reading.demo import CONFIG, DATASET
from cet_reading.final_evaluation import evaluate_labeled, score_pairs
from cet_reading.model_bundle import load_bundle, save_bundle


class FinalEvaluationTests(unittest.TestCase):
    def test_partial_labels_rejected_and_pair_scores_cover_all_methods(self):
        data = read_json(DATASET)
        labels = {'reviewer': 'software-test fixture', 'labels': [
            {**a, 'usable': True} for a in data['annotations']]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_bundle(data, root / 'model', workflow_config=CONFIG)
            bundle, _ = load_bundle(data, root / 'model')
            args = data, bundle, data['passages'], data['questions']
            with self.assertRaisesRegex(DataError, 'Review IDs differ'):
                evaluate_labeled(*args, {**labels, 'labels': labels['labels'][:-1]})
            metrics, _, rec, _, _ = evaluate_labeled(*args, labels)
            self.assertEqual(metrics['usable'], 16)
            self.assertEqual(metrics['needs_confirmation'], 1)
            pairs = sorted({(r['question_id'], cid) for rows in rec.values() for r in rows for cid in r['ids']})
            self.assertGreater(len(pairs), 0)
            src, judgments, result = (root / f'{n}.json' for n in ('source', 'judgments', 'result'))
            write_json(src, rec)
            completed = [{'query_id': a, 'candidate_id': b, 'relevant': True} for a, b in pairs]
            write_json(judgments, {'reviewer': 'fixture', 'pairs': completed[:-1]})
            with self.assertRaisesRegex(DataError, 'cover every distinct'):
                score_pairs(src, judgments, result)
            write_json(judgments, {'reviewer': 'fixture', 'pairs': completed})
            score_pairs(src, judgments, result)
            report = read_json(result)
            self.assertEqual(report['reviewed_pairs'], len(pairs))
            for name, rows in rec.items():
                expected = sum(len(row['ids']) for row in rows) / (3 * len(rows))
                self.assertAlmostEqual(report['methods'][name]['precision_at_3'], expected)
