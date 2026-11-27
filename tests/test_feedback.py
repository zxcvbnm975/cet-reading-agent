"""Feedback loop: split mistake reasons, corrections, exclusions and history."""
import copy
import json
import sqlite3
import unittest
from uuid import uuid4

from cet_reading import agent_history, feedback
from cet_reading.data import DataError, read_json
from cet_reading.study import Study
from cet_reading.upstream import DEMO
from cet_reading.workflow import validate_config


WORKFLOW_CONFIG = validate_config({
    "version": "feedback-test",
    "confirmation": {"minimum_score": .6, "minimum_gap": .15,
                     "always_confirm": True, "abstain_on_rule_miss": True},
    "retrieval": {"method": "word_overlap", "query_mode": "stem_options",
                  "use_references": True, "scope_aware": True},
    "recommendation": {"method": "soft", "skill_weight": .5, "minimum_similarity": .1,
                       "minimum_score": .1, "exclude_same_paper": True},
})


class RuleAbstentionTests(unittest.TestCase):
    def test_rule_miss_exposes_only_a_model_candidate_and_requires_a_choice(self):
        study = Study(read_json(DEMO), classifier_config={
            "strategy": "rules", "feature_mode": "stem", "c": 1.0}, workflow_config=WORKFLOW_CONFIG)
        analysis = study.analyze("demo-library-q1", None, None, set())
        suggestion = analysis["system_suggestion"]
        self.assertTrue(suggestion["candidate_only"])
        self.assertFalse(suggestion["available"])
        self.assertEqual(suggestion["source"], "rule_abstention")
        self.assertEqual(suggestion["skill"], analysis["prediction_source"] and
                         analysis["confirmation_candidates"][0]["skill"])
        with self.assertRaises(DataError):
            feedback.skill({"mode": "adopt"}, {"system_suggestion": suggestion})
        value, _ = feedback.skill({"mode": "choose", "skill": suggestion["skill"]},
                                  {"system_suggestion": suggestion})
        self.assertEqual(value["mode"], "choose")


def display_snapshot():
    return {
        "system_suggestion": {"skill": "inference", "available": True,
                              "candidate_only": False, "label": "推理判断"},
        "confirmation_candidates": [
            {"skill": "inference", "model_reference_score": .62, "explanation": "当前分类方案的建议"},
            {"skill": "detail", "model_reference_score": .28, "explanation": "另一种可能"},
        ],
        "prediction_source": "keyword_rules",
        "evidence": {"status": "candidates",
                     "paragraphs": [{"paragraph_id": "p4", "text": "four"}]},
        "recommendations": [
            {"question_id": "q1", "skill": "inference", "stem": "one", "title": "paper-a",
             "operation_hint": {"operation": "inference", "label": "推导隐含结论"}},
            {"question_id": "q2", "skill": "detail", "stem": "two", "title": "paper-b"},
        ],
        "effective_skill": "inference", "confirmed_skill": "inference",
        "requires_confirmation": False,
    }


class FeedbackValidationTests(unittest.TestCase):
    def setUp(self):
        self.display = display_snapshot()
        self.paragraphs = [{"paragraph_id": f"p{index}", "text": f"paragraph {index}"}
                           for index in range(1, 10)]

    def test_skill_has_three_direct_actions_and_records_objection_separately(self):
        value, objection = feedback.skill({"mode": "adopt"}, self.display)
        self.assertEqual(value, {"skill": "inference", "mode": "adopt", "note": None})
        self.assertIsNone(objection)
        value, objection = feedback.skill({"mode": "choose", "skill": "detail", "note": "依据不同"}, self.display)
        self.assertEqual(value["skill"], "detail")
        self.assertEqual(objection, "skill_mismatch")
        value, objection = feedback.skill({"mode": "defer"}, self.display)
        self.assertIsNone(value["skill"])
        self.assertEqual(value["mode"], "defer")
        self.assertIsNone(objection)

    def test_adopting_is_rejected_when_only_a_model_candidate_was_shown(self):
        candidate = copy.deepcopy(self.display)
        candidate["system_suggestion"].update({"available": False, "candidate_only": True})
        with self.assertRaises(DataError):
            feedback.skill({"mode": "adopt"}, candidate)
        value, _ = feedback.skill({"mode": "choose", "skill": "inference"}, candidate)
        self.assertEqual(value["skill"], "inference")

    def test_legacy_locating_error_cannot_be_written_as_a_mistake_reason(self):
        with self.assertRaises(DataError):
            feedback.reason({"reason": "定位错误"})
        value, objection = feedback.reason({"reason": "找错依据"})
        self.assertEqual(value["reason"], "找错依据")
        self.assertIsNone(objection)
        self.assertEqual(feedback.reason({"reason": None})[0], {"reason": None})

    def test_evidence_is_paragraph_scoped_and_keeps_global_and_not_found_distinct(self):
        value, objection = feedback.evidence(
            {"scope": "paragraphs", "paragraph_ids": ["p8", "p2"], "note": "结论在末段"}, self.paragraphs)
        self.assertEqual(value["paragraph_ids"], ["p2", "p8"])
        self.assertEqual(objection, "evidence_inaccurate")
        self.assertEqual(feedback.evidence({"scope": "global"}, self.paragraphs)[0]["scope"], "global")
        self.assertEqual(feedback.evidence({"scope": "not_found"}, self.paragraphs)[0]["scope"], "not_found")
        with self.assertRaises(DataError):
            feedback.evidence({"scope": "paragraphs", "paragraph_ids": []}, self.paragraphs)
        with self.assertRaises(DataError):
            feedback.evidence({"scope": "paragraphs", "paragraph_ids": ["p99"]}, self.paragraphs)
        with self.assertRaises(DataError):
            feedback.evidence({"scope": "global", "paragraph_ids": ["p1"]}, self.paragraphs)

    def test_recommendation_reasons_record_what_the_user_actually_saw(self):
        value, objection = feedback.recommendation(
            {"question_id": "q1", "reason": "skill_mismatch", "suggested_skill": "detail"}, self.display)
        self.assertEqual(value["displayed_skill"], "inference")
        self.assertEqual(value["suggested_skill"], "detail")
        self.assertEqual(objection, "recommendation_unsuitable")
        with self.assertRaises(DataError):
            feedback.recommendation(
                {"question_id": "q1", "reason": "skill_mismatch", "suggested_skill": "inference"}, self.display)
        value, _ = feedback.recommendation(
            {"question_id": "q1", "reason": "focus_mismatch", "expected_focus": "定位事实或结果"}, self.display)
        self.assertEqual(value["actual_focus"], "推导隐含结论")
        value, _ = feedback.recommendation({"question_id": "q2", "reason": "already_done"}, self.display)
        self.assertEqual(value["reason"], "already_done")
        with self.assertRaises(DataError):
            feedback.recommendation({"question_id": "missing", "reason": "already_done"}, self.display)

    def test_withdraw_requires_an_event_identifier(self):
        value, objection = feedback.withdraw({"event_id": "abc-123"})
        self.assertEqual(value["event_id"], "abc-123")
        self.assertIsNone(objection)
        with self.assertRaises(DataError):
            feedback.withdraw({})
        with self.assertRaises(DataError):
            feedback.validate("unknown", {}, display=self.display, paragraphs=self.paragraphs)


class AgentFeedbackHistoryTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
          CREATE TABLE sessions(id INTEGER PRIMARY KEY,paper_id INTEGER,mode TEXT,scope_json TEXT,session_key TEXT,submitted_at TEXT,result_json TEXT);
          CREATE TABLE questions(uid TEXT PRIMARY KEY,paper_id INTEGER,answer TEXT,status TEXT);
          INSERT INTO sessions(id,paper_id) VALUES(1,1);
          INSERT INTO questions VALUES('candidate',2,'A','ok');
          INSERT INTO questions VALUES('q1',2,'A','ok');
        """)
        agent_history.init(self.conn)
        self.display = display_snapshot()
        self.analysis = {
            "predicted_skill": "inference", "prediction_source": "keyword_rules",
            "scores": {"inference": .62, "detail": .28}, "model_predicted_skill": "inference",
            "confirmed_skill": None, "reason": None, "requires_confirmation": True,
            "effective_skill": "inference", "evidence": {"status": "candidates", "paragraphs": []},
            "recommendations": [], "confirmation_reasons": ["当前验证证据不足，暂需确认"],
            "confirmation_candidates": self.display["confirmation_candidates"],
            "system_suggestion": self.display["system_suggestion"],
            "user_evidence": None, "user_skill_mode": None,
        }
        self.view = agent_history.record(self.conn, 1, "origin", self.analysis, {"version": "test"},
                                         run_kind="view")

    def tearDown(self):
        self.conn.close()

    def _apply(self, kind, value, objection=None):
        run_id, request_id = uuid4().hex, uuid4().hex
        agent_history.insert_run(
            self.conn, run_id, 1, "origin", {"version": "test"}, parent_run_id=self.view,
            original={"predicted_skill": "inference"}, run_kind=kind, request_id=request_id,
            display=self.display, change={"kind": kind, "value": value})
        handlers = {
            "skill": agent_history.apply_skill,
            "reason": agent_history.apply_reason,
            "evidence": agent_history.apply_evidence,
            "recommendation": agent_history.apply_recommendation,
            "withdraw": agent_history.apply_withdraw,
        }
        event_id = handlers[kind](self.conn, run_id, self.view, 1, "origin", value, objection,
                                  self.display, {"version": "test"}, request_id)
        agent_history.finish_run(self.conn, run_id, {**self.analysis, "confirmed_skill": "inference"})
        return run_id, event_id

    def test_skill_state_restores_the_previous_active_value_after_withdraw(self):
        _, adopted = self._apply("skill", {"skill": "inference", "mode": "adopt", "note": None})
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["skill"], "inference")
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["skill_mode"], "adopt")
        _, changed = self._apply("skill", {"skill": "detail", "mode": "choose", "note": "依据不同"},
                                 "skill_mismatch")
        state = agent_history.state(self.conn, 1, "origin")
        self.assertEqual((state["skill"], state["skill_mode"]), ("detail", "choose"))
        changed_event = agent_history.event(self.conn, changed)
        self.assertEqual(changed_event["objection_type"], "skill_mismatch")
        self._apply("withdraw", {"event_id": changed})
        restored = agent_history.state(self.conn, 1, "origin")
        self.assertEqual((restored["skill"], restored["skill_mode"]), ("inference", "adopt"))
        self.assertEqual(agent_history.event(self.conn, changed)["status"], "withdrawn")
        active = agent_history.active_changes(self.conn, 1, "origin")
        self.assertEqual([item["event_id"] for item in active if item["kind"] == "skill"], [adopted])
        self.assertTrue(any(item["kind"] == "withdraw" for item in agent_history.history(self.conn, 1)["feedback_events"]))

    def test_defer_persists_an_unconfirmed_state(self):
        _, event_id = self._apply("skill", {"skill": None, "mode": "defer", "note": None})
        state = agent_history.state(self.conn, 1, "origin")
        self.assertIsNone(state["skill"])
        self.assertEqual(state["skill_mode"], "defer")
        self.assertEqual(agent_history.event(self.conn, event_id)["value"]["mode"], "defer")

    def test_withdraw_restores_legacy_values_without_feedback_events(self):
        self.conn.execute(
            "INSERT INTO reading_agent_feedback(session_id,uid,skill,reason) VALUES(1,'origin',?,?)",
            ("inference", "定位错误"))
        _, skill_event = self._apply("skill", {"skill": "detail", "mode": "choose", "note": None})
        _, reason_event = self._apply("reason", {"reason": "句子没理解"})
        self._apply("withdraw", {"event_id": skill_event})
        restored = agent_history.state(self.conn, 1, "origin")
        self.assertEqual((restored["skill"], restored["skill_mode"]), ("inference", "legacy"))
        self.assertEqual(restored["reason"], "句子没理解")
        self._apply("withdraw", {"event_id": reason_event})
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["reason"], "定位错误")

    def test_withdraw_old_events_recovers_their_displayed_initial_state(self):
        self.display.update(confirmed_skill="inference", user_skill_mode="legacy", reason="定位错误")
        _, event_id = self._apply("skill", {"skill": "detail", "mode": "choose", "note": None})
        # The previous version did not store previous_value_json.
        self.conn.execute("UPDATE agent_feedback_events SET previous_value_json=NULL WHERE event_id=?", (event_id,))
        self._apply("withdraw", {"event_id": event_id})
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["skill"], "inference")

    def test_withdrawing_all_changes_restores_initial_state_in_any_order(self):
        self.conn.execute(
            "INSERT INTO reading_agent_feedback(session_id,uid,skill,reason) VALUES(1,'origin','inference',NULL)")
        _, first = self._apply("skill", {"skill": "detail", "mode": "choose", "note": None})
        _, second = self._apply("skill", {"skill": "vocabulary", "mode": "choose", "note": None})
        self._apply("withdraw", {"event_id": first})
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["skill"], "vocabulary")
        self._apply("withdraw", {"event_id": second})
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["skill"], "inference")

    def _confirmed_practice_run(self):
        self._apply("skill", {"skill": "inference", "mode": "choose", "note": None})
        return agent_history.record(self.conn, 1, "origin", {
            **self.analysis, "requires_confirmation": False, "confirmed_skill": "inference",
            "recommendations": [{"question_id": "q1", "skill": "inference"}],
        }, {"version": "test"}, run_kind="view")

    def test_old_practice_run_cannot_bypass_a_later_defer(self):
        run_id = self._confirmed_practice_run()
        self._apply("skill", {"skill": None, "mode": "defer", "note": None})
        with self.assertRaisesRegex(DataError, "确认"):
            agent_history.practice(self.conn, run_id, "q1", "deferred-practice")
        self.assertEqual(self.conn.execute("SELECT count(*) FROM sessions").fetchone()[0], 1)

    def test_old_practice_run_cannot_use_a_different_current_skill(self):
        run_id = self._confirmed_practice_run()
        self._apply("skill", {"skill": "detail", "mode": "choose", "note": None})
        with self.assertRaisesRegex(DataError, "刷新"):
            agent_history.practice(self.conn, run_id, "q1", "outdated-skill-practice")

    def test_old_practice_run_cannot_start_an_excluded_question(self):
        run_id = self._confirmed_practice_run()
        self._apply("recommendation", {"question_id": "q1", "reason": "already_done"})
        with self.assertRaisesRegex(DataError, "排除"):
            agent_history.practice(self.conn, run_id, "q1", "excluded-practice")

    def test_created_practice_retry_is_preserved_after_defer_and_exclusion(self):
        run_id = self._confirmed_practice_run()
        first = agent_history.practice(self.conn, run_id, "q1", "existing-practice")
        self._apply("skill", {"skill": None, "mode": "defer", "note": None})
        self._apply("recommendation", {"question_id": "q1", "reason": "already_done"})
        retry = agent_history.practice(self.conn, run_id, "q1", "existing-practice")
        self.assertEqual(first["session_id"], retry["session_id"])
        self.assertTrue(retry["already_created"])
        self.assertEqual(self.conn.execute("SELECT count(*) FROM sessions").fetchone()[0], 2)

    def test_reason_and_evidence_feedback_do_not_invalidate_confirmed_practice(self):
        run_id = self._confirmed_practice_run()
        self._apply("reason", {"reason": "句子没理解"})
        self._apply("evidence", {"scope": "global", "paragraph_ids": [], "note": None})
        self.assertFalse(agent_history.practice(self.conn, run_id, "q1", "valid-old-practice")["already_created"])

    def test_reason_only_does_not_disable_an_automatically_accepted_run(self):
        run_id = agent_history.record(self.conn, 1, "origin", {
            **self.analysis, "requires_confirmation": False,
            "recommendations": [{"question_id": "q1", "skill": "inference"}],
        }, {"version": "test"}, run_kind="view")
        self._apply("reason", {"reason": "句子没理解"})
        self.assertFalse(agent_history.practice(self.conn, run_id, "q1", "automatic-practice")["already_created"])

    def test_evidence_and_reason_are_separate_and_withdrawable(self):
        _, evidence_id = self._apply("evidence", {"scope": "paragraphs", "paragraph_ids": ["p8"],
                                                  "note": "结论在最后一句"})
        _, reason_id = self._apply("reason", {"reason": "句子没理解"})
        state = agent_history.state(self.conn, 1, "origin")
        self.assertEqual(state["evidence"]["paragraph_ids"], ["p8"])
        self.assertEqual(state["reason"], "句子没理解")
        self._apply("withdraw", {"event_id": evidence_id})
        self.assertIsNone(agent_history.state(self.conn, 1, "origin")["evidence"])
        self.assertEqual(agent_history.state(self.conn, 1, "origin")["reason"], "句子没理解")
        self._apply("withdraw", {"event_id": reason_id})
        self.assertIsNone(agent_history.state(self.conn, 1, "origin")["reason"])

    def test_recommendation_exclusion_is_scoped_and_withdrawable(self):
        _, event_id = self._apply("recommendation", {
            "question_id": "q1", "reason": "already_done", "displayed_skill": "inference"})
        self.assertEqual([row["question_id"] for row in agent_history.active_exclusions(self.conn, 1, "origin")], ["q1"])
        agent_history.mark_event_recommendations(self.conn, event_id, True)
        self.assertTrue(agent_history.event(self.conn, event_id)["recommendation_updated"])
        self._apply("withdraw", {"event_id": event_id})
        self.assertEqual(agent_history.active_exclusions(self.conn, 1, "origin"), [])
        self.assertEqual(agent_history.event(self.conn, event_id)["status"], "withdrawn")

    def test_request_ids_are_idempotent(self):
        fingerprint = agent_history.fingerprint(1, "origin", "skill", {"mode": "defer"})
        self.assertIsNone(agent_history.get_request(self.conn, "request-one"))
        agent_history.save_request(self.conn, "request-one", fingerprint, self.view,
                                   {"analysis": "saved", "notice": "ok"})
        found = agent_history.get_request(self.conn, "request-one")
        self.assertEqual(found["fingerprint"], fingerprint)
        self.assertEqual(found["response"]["notice"], "ok")

    def test_history_counts_views_and_feedback_separately(self):
        _, event_id = self._apply("reason", {"reason": "不确定"})
        counts = agent_history.history(self.conn, 1)["counts"]
        self.assertEqual(counts["analysis_views"], 1)
        self.assertEqual(counts["feedback_events"], 1)
        self.assertEqual(counts["withdrawn_events"], 0)
        self._apply("withdraw", {"event_id": event_id})
        counts = agent_history.history(self.conn, 1)["counts"]
        self.assertEqual(counts["feedback_events"], 2)
        self.assertEqual(counts["withdrawn_events"], 1)
        events = agent_history.history(self.conn, 1)["feedback_events"]
        self.assertTrue(all("display" in item for item in events))

    def test_parent_prediction_is_immutable_and_foreign_parent_is_rejected(self):
        changed = {**self.analysis, "predicted_skill": "vocabulary", "confirmed_skill": "main_idea"}
        new = agent_history.record(self.conn, 1, "origin", changed, {"version": "new"}, self.view,
                                   run_kind="view")
        original = json.loads(self.conn.execute(
            "SELECT original_prediction_json FROM agent_runs WHERE run_id=?", (new,)).fetchone()[0])
        self.assertEqual(original["predicted_skill"], "inference")
        with self.assertRaises(DataError):
            agent_history.record(self.conn, 2, "other", changed, {"version": "new"}, self.view)


if __name__ == "__main__":
    unittest.main()
