"""Regression checks for analysis and candidate filtering."""
from __future__ import annotations

import copy
import unittest

from cet_reading.data import read_json
from cet_reading.study import Study
from cet_reading.upstream import DEMO, paragraphs_for


class StudyTests(unittest.TestCase):
    def test_wrong_question_can_be_confirmed_and_followed_by_fresh_practice(self):
        dataset = read_json(DEMO)
        # Make one otherwise eligible passage a duplicate of the current article.
        dataset["passages"][1]["duplicate_group_id"] = dataset["passages"][0]["duplicate_group_id"]
        study = Study(dataset)
        key = "demo-library-q2"
        pending = study.analyze(key, None, None, set())
        self.assertTrue(pending["needs_confirmation"])
        self.assertEqual(pending["recommendations"], [])

        seen = {"demo-cups-q2"}
        analysis = study.analyze(key, "inference", "定位错误", seen)
        self.assertEqual(analysis["evidence"]["status"], "candidates")
        self.assertIn("p3", [row["paragraph_id"] for row in analysis["evidence"]["paragraphs"]])
        self.assertEqual(analysis["reason"], "定位错误")
        self.assertEqual([row["question_id"] for row in analysis["recommendations"]], ["demo-bikes-q2"])

    def test_unlabeled_practice_catalog_does_not_train_the_classifier(self):
        dataset = read_json(DEMO)
        q = copy.deepcopy(dataset["questions"][-1])
        q["question_id"] = "unlabeled-practice"
        q["stem"] += " TokenFromOperationalCatalog"
        study = Study(dataset, catalog=(dataset["passages"], [q]))
        self.assertNotIn("tokenfromoperationalcatalog", study.model.named_steps["tfidf"].vocabulary_)
        self.assertEqual(study.analyze(q["question_id"], "main_idea", None, set())["evidence"]["status"], "global")

    def test_offsets_correspond_to_browser_utf16_paragraph_boundaries(self):
        self.assertEqual(
            paragraphs_for({"passage": "A📚. Second."}, [5]),
            ["A📚.", "Second."],
        )


if __name__ == "__main__":
    unittest.main()

