"""Validate the pilot contract before importing or modeling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SKILLS = ("detail", "inference", "main_idea", "vocabulary")
EXAM_TYPES = ("cet4", "cet6", "kaoyan")
SPLITS = ("train", "validation", "test")


class DataError(ValueError):
    """An input does not satisfy the pilot data contract."""


def read_json(path: str | Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot read JSON {path}: {exc}") from exc


def fingerprint(dataset: dict) -> str:
    content = json.dumps(dataset, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _require(condition: bool, message: str):
    if not condition:
        raise DataError(message)


def _records(dataset: dict, name: str, key: str) -> dict:
    rows = dataset.get(name)
    _require(isinstance(rows, list) and bool(rows), f"{name}: expected a nonempty list")
    index = {}
    for row in rows:
        _require(isinstance(row, dict), f"{name}: each row must be an object")
        identifier = row.get(key)
        _require(isinstance(identifier, str) and bool(identifier.strip()),
                 f"{name}: missing {key}")
        _require(identifier not in index, f"{name}: duplicate {identifier}")
        index[identifier] = row
    return index


def validate(dataset: dict) -> dict:
    _require(isinstance(dataset, dict), "Dataset must be an object")
    for field in ("dataset_id", "version", "kind"):
        _require(isinstance(dataset.get(field), str) and bool(dataset[field].strip()),
                 f"Missing dataset {field}")
    _require(dataset["kind"] in ("authored_demo", "real_ai_pilot", "formal"), "Unknown dataset kind")
    sources = _records(dataset, "sources", "source_id")
    passages = _records(dataset, "passages", "passage_id")
    questions = _records(dataset, "questions", "question_id")
    annotations = _records(dataset, "annotations", "question_id")
    groups = {}
    paragraph_ids = {}
    for source in sources.values():
        _require(bool(source.get("usage_basis")), "Source needs usage_basis")
        _require(isinstance(source.get("redistribution_allowed"), bool),
                 "Source needs an explicit redistribution_allowed flag")
    for identifier, passage in passages.items():
        _require(passage.get("source_id") in sources, f"{identifier}: unknown source")
        _require(passage.get("exam_type") in EXAM_TYPES, f"{identifier}: unsupported exam type")
        split = passage.get("split")
        _require(split in SPLITS, f"{identifier}: unknown split")
        group = passage.get("duplicate_group_id")
        _require(isinstance(group, str) and bool(group.strip()),
                 f"{identifier}: missing duplicate_group_id")
        _require(group not in groups or groups[group] == split,
                 f"Group leakage: {group} occurs in different splits")
        groups[group] = split
        paragraphs = passage.get("paragraphs")
        _require(isinstance(paragraphs, list) and bool(paragraphs),
                 f"{identifier}: no paragraphs")
        seen = set()
        for paragraph in paragraphs:
            _require(isinstance(paragraph, dict), f"{identifier}: invalid paragraph")
            pid = paragraph.get("paragraph_id")
            _require(isinstance(pid, str) and bool(pid.strip()) and pid not in seen,
                     f"{identifier}: missing or duplicate paragraph ID")
            _require(isinstance(paragraph.get("text"), str)
                     and bool(paragraph["text"].strip()), f"{identifier}: empty text")
            seen.add(pid)
        paragraph_ids[identifier] = seen

    counts = {split: {skill: 0 for skill in SKILLS} for split in SPLITS}
    for identifier, question in questions.items():
        passage_id = question.get("passage_id")
        _require(passage_id in passages, f"{identifier}: unknown passage")
        _require(isinstance(question.get("stem"), str) and bool(question["stem"].strip()),
                 f"{identifier}: missing stem")
        options = question.get("options")
        _require(isinstance(options, dict) and set(options) == set("ABCD"),
                 f"{identifier}: expected options A/B/C/D")
        _require(all(isinstance(x, str) and bool(x.strip()) for x in options.values()),
                 f"{identifier}: empty option")
        answer = question.get("reference_answer")
        _require(answer is None or (isinstance(answer, str) and answer in options),
                 f"{identifier}: invalid answer")
        if answer is not None:
            _require(bool(question.get("answer_source")),
                     f"{identifier}: missing answer_source")
        _require(question.get("status") in ("reviewed", "needs_review"),
                 f"{identifier}: invalid question status")
        _require(identifier in annotations, f"{identifier}: annotation missing")
        annotation = annotations[identifier]
        skill = annotation.get("primary_skill")
        _require(skill in SKILLS, f"{identifier}: unknown skill")
        evidence_type = annotation.get("evidence_type")
        _require(evidence_type in ("local", "global", "unavailable"),
                 f"{identifier}: invalid evidence type")
        evidence = annotation.get("evidence_paragraph_ids")
        _require(isinstance(evidence, list)
                 and all(isinstance(pid, str) for pid in evidence)
                 and len(evidence) == len(set(evidence)),
                 f"{identifier}: invalid evidence IDs")
        _require(set(evidence) <= paragraph_ids[passage_id],
                 f"{identifier}: evidence outside its passage")
        _require((evidence_type == "local") == bool(evidence),
                 f"{identifier}: only local evidence may specify paragraph IDs")
        allowed_status = {
            "authored_demo": ("authored_demo", "reviewed"),
            "real_ai_pilot": ("ai_provisional",),
            "formal": ("reviewed",),
        }[dataset["kind"]]
        _require(annotation.get("status") in allowed_status,
                 f"{identifier}: annotation status does not match dataset kind")
        counts[passages[passage_id]["split"]][skill] += 1
    _require(set(annotations) == set(questions), "Annotation/question IDs differ")
    # A frozen final-test article (or its companion from the same paper) must
    # never silently enter a subsequent training/validation dataset.
    from .holdout import assert_development_safe
    assert_development_safe(dataset)
    return {
        "dataset_id": dataset["dataset_id"], "kind": dataset["kind"],
        "sha256": fingerprint(dataset), "passages": len(passages),
        "questions": len(questions), "class_counts": counts,
    }


def model_text(question: dict, include_options: bool = True) -> str:
    """Allowlist features; never include labels, answers or explanations."""
    parts = [question["stem"]]
    if include_options:
        parts.extend(question["options"][key] for key in "ABCD")
    return " ".join(parts)


def model_rows(dataset: dict, split: str) -> list[dict]:
    from .holdout import assert_development_safe
    # The existing train command evaluates its test split on every run. Keep the
    # newly reserved holdout out until a deliberate final-evaluation workflow exists.
    assert_development_safe(dataset, forbid_test=split == "test")
    passages = {p["passage_id"]: p for p in dataset["passages"]}
    labels = {a["question_id"]: a for a in dataset["annotations"]}
    return [
        {
            "question_id": q["question_id"],
            "group": passages[q["passage_id"]]["duplicate_group_id"],
            "text": model_text(q),
            "label": labels[q["question_id"]]["primary_skill"],
        }
        for q in dataset["questions"]
        if passages[q["passage_id"]]["split"] == split and q["status"] == "reviewed"
    ]

