"""Validation for the student feedback loop.

The panel separates two questions that used to be mixed together:

* why *I* got the question wrong (student self-report);
* where the *system* was wrong (skill, evidence or recommendation objection).

This module only validates and normalises payloads. Persistence lives in
``agent_history`` and the HTTP surface lives in ``agent_api``.
"""
from __future__ import annotations

from .data import DataError, SKILLS
from .operations import NAMES as OPERATION_NAMES

MISTAKE_REASONS = ("找错依据", "句子没理解", "选项理解偏差", "不确定")
# Old records may still contain this value. New writes must use the split reasons.
LEGACY_REASONS = ("定位错误",)
SKILL_MODES = ("adopt", "choose", "defer")
EVIDENCE_SCOPES = ("paragraphs", "global", "not_found")
RECOMMENDATION_REASONS = ("skill_mismatch", "focus_mismatch", "already_done")
FEEDBACK_KINDS = ("skill", "reason", "evidence", "recommendation", "withdraw")
MAX_NOTE = 1000
MAX_EVENT_ID = 128


def _note(value, field="补充理由"):
    if value is None:
        return None
    if not isinstance(value, str):
        raise DataError(f"{field}必须是文字。")
    text = value.strip()
    if len(text) > MAX_NOTE:
        raise DataError(f"{field}过长，请控制在{MAX_NOTE}字以内。")
    return text or None


def _payload_dict(payload):
    if not isinstance(payload, dict):
        raise DataError("反馈内容格式不正确。")
    return payload


def displayed_suggestion(display):
    """Return the skill the panel actually showed as the system suggestion."""
    display = display or {}
    system = display.get("system_suggestion")
    if isinstance(system, dict) and system.get("skill") in SKILLS:
        return system
    candidates = display.get("confirmation_candidates") or []
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        skill = candidates[0].get("skill")
        if skill in SKILLS:
            return {"skill": skill, "available": True, "candidate_only": False,
                    "source": display.get("prediction_source")}
    predicted = display.get("predicted_skill")
    if predicted in SKILLS:
        return {"skill": predicted, "available": True, "candidate_only": False,
                "source": display.get("prediction_source")}
    return {"skill": None, "available": False, "candidate_only": True,
            "source": display.get("prediction_source")}


def skill(payload, display):
    payload = _payload_dict(payload)
    mode = payload.get("mode")
    if mode not in SKILL_MODES:
        raise DataError("请选择“采用建议”“修改技能”或“暂时无法判断”。")
    note = _note(payload.get("note"), "技能补充理由")
    system = displayed_suggestion(display)
    if mode == "defer":
        if payload.get("skill") not in (None, ""):
            raise DataError("暂时无法判断时不应同时提交确认技能。")
        return {"skill": None, "mode": "defer", "note": note}, None
    if mode == "adopt":
        if not system.get("skill") or system.get("candidate_only") or not system.get("available", True):
            raise DataError("当前只有模型候选，请直接选择一个技能。")
        requested = payload.get("skill")
        if requested not in (None, "", system["skill"]):
            raise DataError("系统建议已经变化，请刷新分析后重试。")
        return {"skill": system["skill"], "mode": "adopt", "note": note}, None
    chosen = payload.get("skill")
    if chosen not in SKILLS:
        raise DataError("请选择有效的考查技能。")
    objection = "skill_mismatch" if chosen != system.get("skill") else None
    return {"skill": chosen, "mode": "choose", "note": note}, objection


def reason(payload):
    payload = _payload_dict(payload)
    value = payload.get("reason")
    if value in (None, ""):
        return {"reason": None}, None
    if value in LEGACY_REASONS:
        raise DataError("“定位错误”已拆分为做题错因与系统异议，请重新选择。")
    if value not in MISTAKE_REASONS:
        raise DataError("请选择有效的做题错因。")
    return {"reason": value}, None


def evidence(payload, paragraphs):
    payload = _payload_dict(payload)
    scope = payload.get("scope")
    if scope not in EVIDENCE_SCOPES:
        raise DataError("请选择段落、需要结合全文或暂时找不到依据。")
    note = _note(payload.get("note"), "补充理由")
    raw = payload.get("paragraph_ids")
    if raw is None:
        raw = []
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise DataError("依据段落格式不正确。")
    order = {item["paragraph_id"]: index for index, item in enumerate(paragraphs)}
    unknown = sorted({item for item in raw if item not in order})
    if unknown:
        raise DataError("所选段落不属于当前文章，请刷新后重试。")
    ids = sorted(set(raw), key=lambda item: order[item])
    if scope == "paragraphs" and not ids:
        raise DataError("请至少选择一个段落，或改为“需要结合全文”。")
    if scope in ("global", "not_found") and ids:
        raise DataError("需要结合全文或暂时找不到依据时不应同时选择段落。")
    return {"scope": scope, "paragraph_ids": ids, "note": note}, "evidence_inaccurate"


def recommendation(payload, display):
    payload = _payload_dict(payload)
    question_id = payload.get("question_id")
    if not isinstance(question_id, str) or not question_id:
        raise DataError("推荐题标识缺失。")
    rows = (display or {}).get("recommendations") or []
    item = next((row for row in rows if isinstance(row, dict) and row.get("question_id") == question_id), None)
    if item is None:
        raise DataError("该题不在本次展示的推荐中，请刷新分析。")
    why = payload.get("reason")
    if why not in RECOMMENDATION_REASONS:
        raise DataError("请选择推荐不合适的具体理由。")
    displayed_skill = item.get("skill") or item.get("predicted_skill")
    note = _note(payload.get("note"), "补充说明")
    value = {
        "question_id": question_id, "reason": why,
        "displayed_skill": displayed_skill,
        "displayed_stem": item.get("stem", ""), "displayed_title": item.get("title", ""),
    }
    operation = item.get("operation_hint") if isinstance(item.get("operation_hint"), dict) else {}
    actual_focus = operation.get("label") or OPERATION_NAMES.get(operation.get("operation"), "")
    if why == "skill_mismatch":
        suggested = payload.get("suggested_skill")
        if suggested not in SKILLS:
            raise DataError("请选择你认为这道题实际考查的技能。")
        if suggested == displayed_skill:
            raise DataError("所选技能与原推荐一致，可改用“练习重点不同”并说明具体差异。")
        value["suggested_skill"] = suggested
    elif why == "focus_mismatch":
        expected = payload.get("expected_focus")
        if expected not in (None, "") and expected not in OPERATION_NAMES.values():
            raise DataError("请从给出的练习重点中选择。")
        if not expected and not note:
            raise DataError("请选择或填写具体的练习重点差异。")
        value["expected_focus"] = expected or None
        value["focus_note"] = note
        value["actual_focus"] = actual_focus or None
    else:
        value["note"] = note
    return value, "recommendation_unsuitable"


def withdraw(payload):
    payload = _payload_dict(payload)
    event_id = payload.get("event_id")
    if not isinstance(event_id, str) or not event_id or len(event_id) > MAX_EVENT_ID:
        raise DataError("要撤回的修改标识不正确。")
    return {"event_id": event_id}, None


def validate(kind, payload, *, display, paragraphs):
    """Return ``(field, value, objection_type)`` for one feedback request."""
    if kind not in FEEDBACK_KINDS:
        raise DataError("未知的反馈类型。")
    if kind == "skill":
        value, objection = skill(payload, display)
    elif kind == "reason":
        value, objection = reason(payload)
    elif kind == "evidence":
        value, objection = evidence(payload, paragraphs)
    elif kind == "recommendation":
        value, objection = recommendation(payload, display)
    else:
        value, objection = withdraw(payload)
    return kind, value, objection
