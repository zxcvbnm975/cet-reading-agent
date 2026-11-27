"""Fit only training rows; keep pilot outputs distinct from formal results."""
from __future__ import annotations

import json
import platform
from pathlib import Path

from .baseline import RULE_VERSION, predict_skill
from .data import DataError, SKILLS, model_rows, model_text, validate


def text_vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_df=1.0,
    )


def feature_rows(dataset, split, feature_mode='stem_options'):
    if feature_mode not in ('stem', 'stem_options'):
        raise DataError('Unknown classifier feature mode')
    questions = {q['question_id']: q for q in dataset['questions']}
    return [{**row, 'text': model_text(questions[row['question_id']], feature_mode == 'stem_options')}
            for row in model_rows(dataset, split)]


def fit_classifier(rows: list[dict], *, c=1.0):
    import math
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0:
        raise DataError('Logistic regression C must be positive and finite')
    if set(row["label"] for row in rows) != set(SKILLS):
        raise DataError("The training split must contain all four skill classes")
    model = Pipeline([
        ("tfidf", text_vectorizer()),
        ("classifier", LogisticRegression(
            C=float(c), max_iter=2000, class_weight="balanced", random_state=42,
        )),
    ])
    return model.fit([row["text"] for row in rows], [row["label"] for row in rows])


def train(dataset: dict, output: str | Path) -> dict:
    import joblib
    import sklearn
    from sklearn.metrics import classification_report, confusion_matrix

    summary = validate(dataset)
    rows = {split: model_rows(dataset, split)
            for split in ("train", "validation", "test")}
    if any(not partition for partition in rows.values()):
        raise DataError("Training, validation and test each need reviewed questions")
    model = fit_classifier(rows["train"])
    questions = {q["question_id"]: q for q in dataset["questions"]}
    evaluations = {}
    for split in ("validation", "test"):
        partition = rows[split]
        actual = [row["label"] for row in partition]
        predicted = model.predict([row["text"] for row in partition]).tolist()
        scores = model.predict_proba([row["text"] for row in partition])
        rules = [predict_skill(questions[row["question_id"]]["stem"]) for row in partition]
        evaluations[split] = {
            "sample_count": len(partition),
            "logistic_regression": classification_report(
                actual, predicted, labels=list(SKILLS), output_dict=True, zero_division=0),
            "keyword_rules": classification_report(
                actual, rules, labels=list(SKILLS), output_dict=True, zero_division=0),
            "confusion_matrix_labels": list(SKILLS),
            "confusion_matrix": confusion_matrix(actual, predicted, labels=list(SKILLS)).tolist(),
            "predictions": [
                {
                    "question_id": row["question_id"], "group": row["group"],
                    "actual": row["label"], "predicted": guess, "rule_predicted": rule,
                    "model_scores": {label: float(score) for label, score in
                                     zip(model.classes_, probability)},
                }
                for row, guess, rule, probability in zip(partition, predicted, rules, scores)
            ],
        }
    report = {
        "purpose": {
            "authored_demo": "pipeline_smoke_check",
            "real_ai_pilot": "real_question_pilot_pending_human_review",
            "formal": "fixed_configuration_experiment",
        }[dataset["kind"]],
        "warning": ("AUTHORED DEMO ONLY: not real CET data or evidence of effectiveness."
                    if dataset["kind"] == "authored_demo" else
                    "AI annotations; pending independent human review."
                    if dataset["kind"] == "real_ai_pilot" else
                    "Review sample counts, source permissions and labeling limitations."),
        "dataset": summary,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "feature_fields": ["stem", "options.A", "options.B", "options.C", "options.D"],
        "rule_version": RULE_VERSION,
        "parameters": {"C": 1.0, "class_weight": "balanced", "ngram_range": [1, 2],
                       "random_state": 42, "tuning": "none"},
        "fit_partition": "train_only",
        "evaluations": evaluations,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # The CLI requires a new directory to avoid silently rewriting experiment history.
    joblib.dump(model, output / "classifier.joblib")
    (output / "evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

