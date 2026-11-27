"""Run classification, evidence retrieval and recommendation on frozen CET-4 passages."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

import sklearn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

from .baseline import RULE_VERSION, predict_skill
from .data import DataError, SKILLS, model_text, read_json
from .real_data import ANNOTATIONS, BANK, OFFSETS, dataset_from_labels, sample
from .study import Study


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def classification(rows, predictions):
    expected = [row["skill"] for row in rows]
    report = classification_report(
        expected, predictions, labels=list(SKILLS), zero_division=0, output_dict=True,
    )
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "accuracy": sum(a == b for a, b in zip(expected, predictions)) / len(expected),
        "per_skill": {name: report[name] for name in SKILLS},
        "confusion_matrix": confusion_matrix(expected, predictions, labels=list(SKILLS)).tolist(),
    }


def candidates_by_overlap(study, q, paragraphs):
    tokenize = study.retriever.build_analyzer()
    terms = set(tokenize(model_text(q)))
    scores = [len(terms & set(tokenize(p["text"]))) for p in paragraphs]
    return top_evidence(paragraphs, scores)


def top_evidence(paragraphs, scores):
    ranked = sorted(zip(paragraphs, scores), key=lambda pair: -pair[1])
    return [p["paragraph_id"] for p, score in ranked[:2] if score > 0]


def evidence_comparison(study, row, annotation):
    q = study.questions[row["question_id"]]
    paragraphs = study.passages[q["passage_id"]]["paragraphs"]
    transform = study.retriever.transform
    scores = cosine_similarity(transform([model_text(q)]), transform([p["text"] for p in paragraphs]))[0]
    gold = annotation["evidence_paragraph_ids"]
    routed = study.evidence(row["question_id"], row["prediction"])
    methods = {
        "word_overlap": candidates_by_overlap(study, q, paragraphs),
        "tfidf": top_evidence(paragraphs, scores),
        "app_with_predicted_skill": [p["paragraph_id"] for p in routed["paragraphs"]],
    }
    return {
        "question_id": row["question_id"], "gold_paragraphs": gold,
        "predictions": methods,
        "hits": {method: bool(set(ids) & set(gold)) for method, ids in methods.items()},
    }


def recommendation_comparison(study, labeled, rows):
    test_ids = {row["question_id"] for row in rows}
    unavailable_to_test = set(study.questions) - test_ids
    result = []

    def group(key):
        return study.passages[study.questions[key]["passage_id"]]["duplicate_group_id"]

    for row in rows:
        key, skill = row["question_id"], row["skill"]
        # Every retrieval candidate is also held out of classifier training.
        eligible = [qid for qid in sorted(test_ids) if group(qid) != group(key)]
        vectors = study.question_vectors
        query = vectors[study.indices[key]]
        similarities = {qid: float(query.multiply(vectors[study.indices[qid]]).sum()) for qid in eligible}
        baseline = []
        groups = set()
        for qid in sorted(eligible, key=lambda qid: (-similarities[qid], qid)):
            if group(qid) not in groups:
                baseline.append(qid)
                groups.add(group(qid))
                if len(baseline) == 3:
                    break
        confirmed = [q["question_id"] for q in study.recommend(key, skill, unavailable_to_test)]
        automatic = []
        if not row["needs_confirmation"]:
            automatic = [
                q["question_id"] for q in study.recommend(key, row["prediction"], unavailable_to_test)
            ]
        modes = {"similarity_only": baseline, "app_after_confirmation": confirmed, "app_automatic": automatic}
        result.append({
            "question_id": key, "gold_skill": skill,
            "relevant_candidates": sum(labeled[qid]["primary_skill"] == skill for qid in eligible),
            "recommendations": modes,
            "relevance": {
                method: [labeled[qid]["primary_skill"] == skill for qid in ids]
                for method, ids in modes.items()
            },
        })
    return result


def recommendation_summary(rows):
    return {
        name: {
            "precision_at_3": mean(sum(row["relevance"][name]) / 3 for row in rows),
            "queries_with_output": sum(bool(row["recommendations"][name]) for row in rows),
            "returned_items": sum(len(row["recommendations"][name]) for row in rows),
            "relevant_items": sum(sum(row["relevance"][name]) for row in rows),
            "precision_given_output": (
                sum(sum(row["relevance"][name]) for row in rows) / returned
                if (returned := sum(len(row["recommendations"][name]) for row in rows)) else None
            ),
            "precision_at_3_by_skill": {
                skill: mean(sum(row["relevance"][name]) / 3 for row in rows if row["gold_skill"] == skill)
                for skill in SKILLS if any(row["gold_skill"] == skill for row in rows)
            },
        }
        for name in ("similarity_only", "app_after_confirmation", "app_automatic")
    }


def review_pairs(rows):
    """Merge method outputs into a review list without disclosing the ranking or labels."""
    return {
        "status": "pending_human_review",
        "guidance": "Judge whether each candidate practices the query's same dominant reading skill. Record true/false and rationale. Candidate order is by ID, not rank.",
        "pairs": [
            {"query_id": row["question_id"], "candidate_id": cid, "relevant": None, "rationale": ""}
            for row in rows
            for cid in sorted({x for ids in row["recommendations"].values() for x in ids})
        ],
    }


def audit_recommendations(rows, pair_results):
    audit = read_json(pair_results)
    judgments = {}
    for pair in audit["pairs"]:
        key = (pair["query_id"], pair["candidate_id"])
        if key in judgments or type(pair["relevant"]) is not bool or not pair["rationale"].strip():
            raise DataError("Each reviewed pair needs a unique ID, Boolean relevance and rationale")
        judgments[key] = pair["relevant"]
    expected = {(pair["query_id"], pair["candidate_id"]) for pair in review_pairs(rows)["pairs"]}
    if (judgments.keys() != expected or not str(audit.get("reviewer", "")).strip()
            or audit.get("status") not in ("human_reviewed", "ai_simulated_review")):
        raise DataError("Complete the frozen review list and identify the reviewer and review type")
    return recommendation_summary([
        {**row, "relevance": {
            method: [judgments[(row["question_id"], cid)] for cid in ids]
            for method, ids in row["recommendations"].items()
        }}
        for row in rows
    ])


def run(bank, offsets, labels, output, reviewed_pairs):
    passages, questions, max_cross_similarity = sample(bank, offsets)
    dataset = dataset_from_labels(passages, questions, labels)
    if not output.is_dir() and output.exists():
        raise DataError("Output must be a directory")
    if output.exists() and any(output.iterdir()):
        raise DataError("Use a new or empty output directory")
    study = Study(dataset)
    annotated = {a["question_id"]: a for a in dataset["annotations"]}
    by_split = defaultdict(list)
    for q in questions:
        key = q["question_id"]
        article = study.passages[q["passage_id"]]
        predicted = study.classification(key)
        by_split[article["split"]].append({
            "question_id": key, "passage_id": article["passage_id"],
            "skill": annotated[key]["primary_skill"], "keyword": predict_skill(q["stem"]),
            "prediction": predicted["predicted_skill"],
            "needs_confirmation": predicted["needs_confirmation"], "scores": predicted["scores"],
        })
    class_report = {}
    for split in ("validation", "test"):
        rows = by_split[split]
        class_report[split] = {
            "keyword_rules": classification(rows, [r["keyword"] for r in rows]),
            "tfidf_logistic": classification(rows, [r["prediction"] for r in rows]),
        }
    test_rows = by_split["test"]
    local_rows = [row for row in test_rows if annotated[row["question_id"]]["evidence_type"] == "local"]
    evidence_rows = [evidence_comparison(study, row, annotated[row["question_id"]]) for row in local_rows]
    rec_rows = recommendation_comparison(study, annotated, test_rows)
    evidence_methods = ("word_overlap", "tfidf", "app_with_predicted_skill")
    metrics = {
        "dataset": study.summary, "annotation_provenance": dataset["annotation_provenance"],
        "label_order": SKILLS, "passage_counts": {split: len({row["passage_id"] for row in rows})
                                                 for split, rows in by_split.items()},
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "inputs_sha256": {"bank": digest(bank), "offsets": digest(offsets), "labels": digest(labels),
                          "frozen_split": digest(ANNOTATIONS / "passage_splits.json")},
        "max_cross_split_passage_trigram_jaccard": max_cross_similarity,
        "classifier": {"features": "stem plus all options", "rule_version": RULE_VERSION,
                       "fixed_parameters": "LogisticRegression(C=1, class_weight=balanced), word TF-IDF (1,2)",
                       "fit_partition": "train", "validation_and_test": class_report,
                       "test_needing_confirmation": sum(row["needs_confirmation"] for row in test_rows)},
        "retrieval": {
            "test_with_local_gold": len(local_rows), "test_excluded": len(test_rows) - len(local_rows),
            "hits_at_2": {name: sum(row["hits"][name] for row in evidence_rows) for name in evidence_methods},
            "hit_at_2": {name: mean(row["hits"][name] for row in evidence_rows) if evidence_rows else None
                         for name in evidence_methods},
        },
        "recommendation": {
            "test_queries": len(rec_rows), "queries_with_same_skill_candidate": sum(
                bool(row["relevant_candidates"]) for row in rec_rows),
            "primary_judging": "Skill label match; labels assigned before model output; pairwise human review pending",
            "same_skill_proxy": recommendation_summary(rec_rows),
        },
    }
    if reviewed_pairs is not None:
        review_info = read_json(reviewed_pairs)
        review_type = review_info["status"]
        metrics["recommendation"][review_type] = {
            "reviewer": review_info["reviewer"],
            "pairs_sha256": digest(reviewed_pairs),
            "results": audit_recommendations(rec_rows, reviewed_pairs),
        }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", metrics)
    write_json(output / "classification_predictions.json", {
        split: by_split[split] for split in ("validation", "test")
    })
    write_json(output / "evidence_predictions.json", evidence_rows)
    write_json(output / "recommendation_predictions.json", rec_rows)
    write_json(output / "recommendation_review_blank.json", review_pairs(rec_rows))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--offsets", type=Path, default=OFFSETS)
    parser.add_argument("--labels", type=Path, default=ANNOTATIONS / "labels_ai.json")
    parser.add_argument("--reviewed-pairs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        metrics = run(args.bank, args.offsets, args.labels, args.output, args.reviewed_pairs)
    except (DataError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({
        "output": str(args.output),
        "annotation_provenance": metrics["annotation_provenance"],
        "test_macro_f1": {k: v["macro_f1"] for k, v in
                          metrics["classifier"]["validation_and_test"]["test"].items()},
        "hit_at_2": metrics["retrieval"]["hit_at_2"],
        "precision_at_3_proxy": {k: v["precision_at_3"] for k, v in
                                 metrics["recommendation"]["same_skill_proxy"].items()},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

