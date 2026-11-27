"""Meaningful checks for grading, data isolation and submitted history."""
from __future__ import annotations

import copy
import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from cet_reading.baseline import predict_skill
from cet_reading.data import DataError, model_text, validate
from cet_reading.grading import grade
from cet_reading.storage import connect, import_dataset, submit

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def temporary_database():
    directory = ROOT / "artifacts"
    directory.mkdir(parents=True, exist_ok=True)
    database = directory / ("test-" + uuid4().hex + ".db")
    try:
        yield database
    finally:
        database.unlink(missing_ok=True)


class PilotContracts(unittest.TestCase):
    def setUp(self):
        self.dataset = json.loads((ROOT / "data/demo/reading_demo.json").read_text(encoding="utf-8"))
        self.attempt = json.loads((ROOT / "data/demo/answers_demo.json").read_text(encoding="utf-8"))

    def test_demo_has_four_classes_in_each_split(self):
        report = validate(self.dataset)
        self.assertEqual(report["questions"], 16)
        for counts in report["class_counts"].values():
            self.assertTrue(all(count > 0 for count in counts.values()))

    def test_related_passages_cannot_cross_splits(self):
        self.dataset["passages"][-1]["duplicate_group_id"] = self.dataset["passages"][0]["duplicate_group_id"]
        with self.assertRaisesRegex(DataError, "Group leakage"):
            validate(self.dataset)

    def test_foreign_evidence_paragraph_is_rejected(self):
        self.dataset["annotations"][0]["evidence_paragraph_ids"] = ["missing"]
        with self.assertRaisesRegex(DataError, "evidence outside"):
            validate(self.dataset)

    def test_features_are_unchanged_by_answers_labels_and_explanations(self):
        question = self.dataset["questions"][0]
        original = model_text(question)
        changed = copy.deepcopy(question)
        changed.update(reference_answer="D", primary_skill="ANSWER_LEAK",
                       reference_explanation="EXPLANATION_LEAK")
        self.assertEqual(model_text(changed), original)
        self.assertNotIn("LEAK", model_text(changed))

    def test_missing_answers_are_not_wrong_and_assistance_is_separate(self):
        result = grade(self.dataset, self.attempt)
        self.assertEqual((result["correct"], result["wrong"], result["unanswered"]), (2, 1, 1))
        self.assertEqual(result["independent_answered"], 2)
        self.assertEqual(result["independent_accuracy"], 0.5)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)

    def test_missing_key_is_not_counted_as_wrong(self):
        self.dataset["questions"][0]["reference_answer"] = None
        result = grade(self.dataset, self.attempt)
        self.assertEqual(result["no_key"], 1)
        self.assertEqual(result["wrong"], 1)

    def test_unknown_scope_and_invalid_choice_are_rejected(self):
        self.attempt["question_ids"].append("missing")
        with self.assertRaises(DataError):
            grade(self.dataset, self.attempt)
        self.attempt["question_ids"].pop()
        self.attempt["answers"]["demo-library-q1"] = "E"
        with self.assertRaises(DataError):
            grade(self.dataset, self.attempt)

    def test_repeat_submission_is_idempotent_and_redo_keeps_first(self):
        with temporary_database() as database:
            first = submit(database, self.dataset, self.attempt, "attempt-1")
            again = submit(database, self.dataset, self.attempt, "attempt-1")
            self.assertFalse(first["already_submitted"])
            self.assertTrue(again["already_submitted"])
            self.assertEqual(first["result"], again["result"])
            changed = copy.deepcopy(self.attempt)
            changed["answers"]["demo-library-q2"] = "C"
            with self.assertRaisesRegex(DataError, "immutable"):
                submit(database, self.dataset, changed, "attempt-1")
            redo = submit(database, self.dataset, changed, "attempt-2")
            self.assertEqual(redo["result"]["wrong"], 0)
            with connect(database) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM submissions").fetchone()[0], 2)

    def test_dataset_import_cannot_silently_replace_existing_materials(self):
        with temporary_database() as database:
            import_dataset(database, self.dataset)
            changed = copy.deepcopy(self.dataset)
            changed["questions"][0]["stem"] = "A changed question?"
            with self.assertRaisesRegex(DataError, "different content"):
                import_dataset(database, changed)

    def test_rule_priority_distinguishes_global_and_word_questions(self):
        self.assertEqual(predict_skill("Which is the best title?"), "main_idea")
        self.assertEqual(predict_skill("The word 'pool' is closest in meaning to:"), "vocabulary")
        self.assertEqual(predict_skill("What can be inferred?"), "inference")
        self.assertEqual(predict_skill("Where was the box placed?"), "detail")


if __name__ == "__main__":
    unittest.main()

