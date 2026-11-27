"""Rebuild the local real-question experiment without redistributing CET text."""
from __future__ import annotations

import json
import sqlite3
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

from sklearn.feature_extraction.text import CountVectorizer

from .data import DataError, SKILLS, read_json
from .upstream import DEFAULT_SOURCE, ROOT, read_catalog

ANNOTATIONS = ROOT / "annotations/cet4_experiment"
BANK = ROOT / "data/private/cet-practice-release.db"
OFFSETS = DEFAULT_SOURCE / "frontend/src/readingParagraphs.json"


def shingles(text):
    words = CountVectorizer().build_analyzer()(text)
    return set(zip(words, words[1:], words[2:]))


def sample(bank=BANK, offsets=OFFSETS):
    def connect():
        conn = sqlite3.connect(Path(bank).resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    all_passages, all_questions = read_catalog(SimpleNamespace(connect=connect), read_json(offsets))
    selected = read_json(ANNOTATIONS / "passage_splits.json")
    available = {row["passage_id"]: row for row in all_passages}
    passages = []
    questions = []
    for split, ids in selected.items():
        for key in ids:
            passage = available[key]
            rows = sorted((q for q in all_questions if q["passage_id"] == key),
                          key=lambda q: q["question_id"])
            if len(passage["paragraphs"]) < 3 or len(rows) != 5:
                raise DataError(f"Unexpected source version or incomplete passage: {key}")
            if any(q["status"] != "reviewed" or q["reference_answer"] not in q["options"] for q in rows):
                raise DataError(f"Source questions need review: {key}")
            passages.append({**passage, "split": split, "exam_type": "cet4",
                             "source_id": "cet-practice-v1.5.0"})
            questions.extend({**q, "answer_source": "cet-practice-v1.5.0"} for q in rows)
    keys = [p["passage_id"] for p in passages]
    groups = [p["duplicate_group_id"] for p in passages]
    if len(set(keys)) != len(keys) or len(set(groups)) != len(groups):
        raise DataError("Duplicate passages in the frozen sample")
    terms = {p["passage_id"]: shingles(" ".join(row["text"] for row in p["paragraphs"]))
             for p in passages}
    cross_split = [
        (len(terms[a["passage_id"]] & terms[b["passage_id"]])
         / max(1, len(terms[a["passage_id"]] | terms[b["passage_id"]])))
        for a, b in combinations(passages, 2) if a["split"] != b["split"]
    ]
    if max(cross_split, default=0) >= 0.75:
        raise DataError("Potential near duplicate across splits")
    return passages, questions, max(cross_split, default=0)


def dataset_from_labels(passages, questions, labels_path):
    rows = read_json(labels_path)
    if not isinstance(rows, dict) or rows.get("provenance") not in (
        "ai_assisted_unverified", "ai_simulated_review", "human_reviewed"
    ):
        raise DataError("Specify the annotation provenance")
    if rows["provenance"] == "human_reviewed" and not str(rows.get("reviewer", "")).strip():
        raise DataError("Human-reviewed labels need the actual reviewer's name or alias")
    entries = rows["labels"]
    ids = {q["question_id"] for q in questions}
    if set(entries) != ids:
        raise DataError(f"Labels differ from frozen sample: missing={sorted(ids - set(entries))}, extra={sorted(set(entries) - ids)}")
    annotations = []
    for uid, item in entries.items():
        skill, paragraphs, rationale = item
        if skill not in SKILLS or not isinstance(rationale, str) or not rationale.strip():
            raise DataError(f"Invalid annotation for {uid}")
        if paragraphs is None and skill != "main_idea":
            raise DataError(f"Only main-idea tasks can use global evidence: {uid}")
        evidence_type = "global" if paragraphs is None else ("local" if paragraphs else "unavailable")
        annotations.append({
            "question_id": uid, "primary_skill": skill,
            "evidence_type": evidence_type, "evidence_paragraph_ids": paragraphs or [],
            "status": "reviewed" if rows["provenance"] == "human_reviewed" else "ai_provisional",
            "rationale": rationale,
        })
    return {
        "dataset_id": "cet4-passage-experiment-v1", "version": "1.0",
        "kind": "formal" if rows["provenance"] == "human_reviewed" else "real_ai_pilot",
        "annotation_provenance": rows["provenance"],
        "sources": [{
            "source_id": "cet-practice-v1.5.0", "usage_basis": "Local evaluation of downloaded official release",
            "redistribution_allowed": False,
        }],
        "passages": passages, "questions": questions, "annotations": annotations,
    }

