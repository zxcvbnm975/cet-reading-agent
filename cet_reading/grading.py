"""Grade objective answers without conflating missing keys and errors."""
from __future__ import annotations

from .data import DataError, validate


def grade(dataset: dict, attempt: dict) -> dict:
    validate(dataset)
    if not isinstance(attempt, dict):
        raise DataError("Attempt must be an object")
    answers = attempt.get("answers")
    if not isinstance(answers, dict):
        raise DataError("Attempt needs an answers object")
    questions = {q["question_id"]: q for q in dataset["questions"]}
    scope = attempt.get("question_ids")
    if (not isinstance(scope, list) or not scope
            or any(not isinstance(qid, str) for qid in scope)
            or len(scope) != len(set(scope)) or not set(scope) <= set(questions)):
        raise DataError("Attempt scope must contain distinct existing question IDs")
    if not set(answers) <= set(scope):
        raise DataError("Answers contain a question outside the attempt")
    revealed = attempt.get("revealed_before_submit", [])
    if (not isinstance(revealed, list)
            or any(not isinstance(qid, str) for qid in revealed)
            or not set(revealed) <= set(scope)):
        raise DataError("Invalid revealed question IDs")

    totals = {key: 0 for key in ("correct", "wrong", "unanswered", "no_key")}
    independent_correct = 0
    independent_answered = 0
    details = []
    for qid in scope:
        question = questions[qid]
        choice = answers.get(qid)
        if choice is not None and choice not in ("A", "B", "C", "D", ""):
            raise DataError(f"{qid}: choice must be A/B/C/D or null")
        assisted = qid in revealed
        if question["reference_answer"] is None or question["status"] != "reviewed":
            verdict = "no_key"
        elif not choice:
            verdict = "unanswered"
        else:
            verdict = "correct" if choice == question["reference_answer"] else "wrong"
        totals[verdict] += 1
        if not assisted and verdict in ("correct", "wrong"):
            independent_answered += 1
            independent_correct += int(verdict == "correct")
        details.append({
            "question_id": qid, "choice": choice or None, "verdict": verdict,
            "reference_answer": question["reference_answer"],
            "revealed_before_submit": assisted,
        })
    graded_count = totals["correct"] + totals["wrong"]
    return {
        "dataset_id": dataset["dataset_id"], "dataset_kind": dataset["kind"],
        **totals,
        "accuracy": totals["correct"] / graded_count if graded_count else None,
        "independent_answered": independent_answered,
        "independent_accuracy": (
            independent_correct / independent_answered if independent_answered else None
        ),
        "details": details,
        "note": "Practice accuracy is not a CET exam score. Assisted attempts are separate.",
    }

