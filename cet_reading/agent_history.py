"""Append-only analysis traces, feedback events and atomic practice links.

The feedback ledger is deliberately append-only. ``reading_agent_feedback`` keeps
the current state for fast loads, while ``agent_feedback_events`` records what was
shown, what the student changed and whether it was withdrawn later.
"""
import json
import hashlib
from datetime import datetime, timezone
from uuid import uuid4

from .data import DataError

FEEDBACK_KINDS = ("skill", "reason", "evidence", "recommendation", "withdraw")


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_columns(conn, table, columns):
    existing = _columns(conn, table)
    for name, declaration in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _workflow_version(model_info):
    config = (model_info or {}).get("configuration")
    if not isinstance(config, dict):
        return "legacy"
    workflow = config.get("workflow")
    return workflow.get("version", "legacy") if isinstance(workflow, dict) else "legacy"


def _dump(value):
    return json.dumps(value, ensure_ascii=False)


def _load(text, default):
    if text in (None, ""):
        return default
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise DataError("反馈记录数据异常，暂时无法读取。") from exc
    return value if isinstance(value, (dict, list)) else default


def _analysis_for_storage(analysis):
    # The article itself is already shown in the left pane; do not duplicate it in every run.
    return {key: value for key, value in analysis.items() if key != "article" and not key.startswith("_")}


def init(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS agent_runs (
      run_id TEXT PRIMARY KEY, parent_run_id TEXT, session_id INTEGER NOT NULL,
      uid TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
      model_version TEXT NOT NULL, workflow_version TEXT NOT NULL,
      original_prediction_json TEXT NOT NULL, confirmed_skill TEXT, self_report_reason TEXT,
      analysis_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS agent_steps (
      id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES agent_runs(run_id),
      step TEXT NOT NULL, status TEXT NOT NULL, payload_json TEXT NOT NULL,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );
    CREATE TABLE IF NOT EXISTS agent_practice_links (
      link_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE,
      run_id TEXT NOT NULL REFERENCES agent_runs(run_id), uid TEXT NOT NULL,
      target_skill TEXT NOT NULL, candidate_skill TEXT NOT NULL,
      session_id INTEGER NOT NULL UNIQUE REFERENCES sessions(id),
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
      completed_at TEXT, verdict TEXT, assisted INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS reading_agent_feedback (
      session_id INTEGER NOT NULL, uid TEXT NOT NULL, skill TEXT, reason TEXT,
      PRIMARY KEY(session_id, uid)
    );
    CREATE TABLE IF NOT EXISTS agent_feedback_events (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      event_id TEXT NOT NULL UNIQUE, run_id TEXT NOT NULL, parent_run_id TEXT,
      session_id INTEGER NOT NULL, uid TEXT NOT NULL,
      kind TEXT NOT NULL, field TEXT NOT NULL, objection_type TEXT,
      value_json TEXT NOT NULL, reason TEXT, display_json TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'active', withdrawn_by TEXT, withdrawn_at TEXT,
      model_version TEXT NOT NULL, workflow_version TEXT NOT NULL,
      request_id TEXT NOT NULL UNIQUE,
      created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_feedback_events_session
      ON agent_feedback_events(session_id, uid, id);
    CREATE TABLE IF NOT EXISTS agent_recommendation_feedback (
      session_id INTEGER NOT NULL, uid TEXT NOT NULL, question_id TEXT NOT NULL,
      feedback_event_id TEXT NOT NULL, reason TEXT NOT NULL,
      suggested_skill TEXT, focus_note TEXT, expected_focus TEXT, actual_focus TEXT,
      created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active', withdrawn_at TEXT,
      PRIMARY KEY(session_id, uid, question_id)
    );
    CREATE TABLE IF NOT EXISTS agent_requests (
      request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, run_id TEXT NOT NULL,
      response_json TEXT NOT NULL, created_at TEXT NOT NULL
    );
    """)
    _add_columns(conn, "agent_runs", {
        "run_kind": "TEXT NOT NULL DEFAULT 'legacy'",
        "request_id": "TEXT",
        "display_json": "TEXT",
        "change_json": "TEXT",
    })
    _add_columns(conn, "reading_agent_feedback", {
        "skill_mode": "TEXT",
        "skill_note": "TEXT",
        "evidence_json": "TEXT",
        "updated_at": "TEXT",
        "last_event_id": "TEXT",
    })
    _add_columns(conn, "agent_feedback_events", {
        "recommendation_updated": "INTEGER NOT NULL DEFAULT 0",
        "previous_value_json": "TEXT",
    })
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_runs_request "
                 "ON agent_runs(request_id) WHERE request_id IS NOT NULL")


def insert_run(conn, run_id, session_id, uid, model_info, *, parent_run_id=None,
               original=None, run_kind="legacy", request_id=None, display=None,
               change=None, analysis=None):
    if analysis is not None:
        original = original or {key: analysis.get(key) for key in
                                ("predicted_skill", "prediction_source", "scores", "model_predicted_skill")}
        confirmed, reason = analysis.get("confirmed_skill"), analysis.get("reason")
    else:
        confirmed, reason = None, None
    conn.execute(
        "INSERT INTO agent_runs(run_id,parent_run_id,session_id,uid,model_version,workflow_version,"
        "original_prediction_json,confirmed_skill,self_report_reason,analysis_json,run_kind,request_id,"
        "display_json,change_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, parent_run_id, session_id, uid,
         (model_info or {}).get("version", "unknown"), _workflow_version(model_info),
         _dump(original or {}), confirmed, reason,
         _dump(_analysis_for_storage(analysis)) if analysis is not None else "{}",
         run_kind, request_id, _dump(display) if display is not None else None,
         _dump(change) if change is not None else None),
    )
    return run_id


def finish_run(conn, run_id, analysis):
    conn.execute("UPDATE agent_runs SET analysis_json=?,confirmed_skill=?,self_report_reason=? WHERE run_id=?",
                 (_dump(_analysis_for_storage(analysis)), analysis.get("confirmed_skill"),
                  analysis.get("reason"), run_id))


def add_step(conn, run_id, step, status, payload):
    conn.execute("INSERT INTO agent_steps(run_id,step,status,payload_json) VALUES(?,?,?,?)",
                 (run_id, step, status, _dump(payload)))


def record(conn, session_id, uid, analysis, model_info, parent_run_id=None, *,
           run_kind="legacy", request_id=None, display=None, change=None):
    """Record one analysis run. Kept compatible with the previous signature."""
    original = {k: analysis[k] for k in ("predicted_skill", "prediction_source", "scores", "model_predicted_skill")}
    if parent_run_id:
        parent = conn.execute("SELECT * FROM agent_runs WHERE run_id=?", (parent_run_id,)).fetchone()
        if parent is None or parent["session_id"] != session_id or parent["uid"] != uid:
            raise DataError("原分析记录不存在或不属于这道题。")
        original = json.loads(parent["original_prediction_json"])
    run_id = uuid4().hex
    insert_run(conn, run_id, session_id, uid, model_info, parent_run_id=parent_run_id,
               original=original, run_kind=run_kind, request_id=request_id,
               display=display, change=change, analysis=analysis)
    steps = [
        ("classification", "complete", original),
        ("confirmation", "pending" if analysis["requires_confirmation"] else "confirmed"
         if analysis["confirmed_skill"] else "automatic",
         {"confirmed_skill": analysis["confirmed_skill"], "reasons": analysis.get("confirmation_reasons", [])}),
        ("evidence", analysis["evidence"]["status"], analysis["evidence"]),
        ("self_report", "provided" if analysis["reason"] else "skipped",
         {"reason": analysis["reason"], "source": "student_self_report"}),
        ("recommendation", "pending_confirmation" if analysis["requires_confirmation"] else "complete",
         {"recommendations": analysis["recommendations"], "meta": analysis.get("recommendation_meta")}),
    ]
    conn.executemany("INSERT INTO agent_steps(run_id,step,status,payload_json) VALUES(?,?,?,?)",
                     [(run_id, step, status, _dump(payload)) for step, status, payload in steps])
    return run_id


def state(conn, session_id, uid):
    row = conn.execute("SELECT * FROM reading_agent_feedback WHERE session_id=? AND uid=?",
                       (session_id, uid)).fetchone()
    if row is None:
        return {"skill": None, "skill_mode": None, "skill_note": None, "reason": None,
                "evidence": None, "updated_at": None, "last_event_id": None}
    evidence = _load(row["evidence_json"], None) if "evidence_json" in row.keys() else None
    skill_mode = row["skill_mode"] if "skill_mode" in row.keys() else None
    if skill_mode is None and row["skill"] is not None:
        skill_mode = "legacy"
    return {
        "skill": row["skill"], "skill_mode": skill_mode,
        "skill_note": row["skill_note"] if "skill_note" in row.keys() else None,
        "reason": row["reason"], "evidence": evidence,
        "updated_at": row["updated_at"] if "updated_at" in row.keys() else None,
        "last_event_id": row["last_event_id"] if "last_event_id" in row.keys() else None,
    }


def _write_state(conn, session_id, uid, values):
    current = state(conn, session_id, uid)
    current.update(values)
    conn.execute(
        "INSERT INTO reading_agent_feedback(session_id,uid,skill,reason,skill_mode,skill_note,"
        "evidence_json,updated_at,last_event_id) VALUES(?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(session_id,uid) DO UPDATE SET skill=excluded.skill,reason=excluded.reason,"
        "skill_mode=excluded.skill_mode,skill_note=excluded.skill_note,evidence_json=excluded.evidence_json,"
        "updated_at=excluded.updated_at,last_event_id=excluded.last_event_id",
        (session_id, uid, current.get("skill"), current.get("reason"),
         current.get("skill_mode"), current.get("skill_note"),
         _dump(current["evidence"]) if current.get("evidence") is not None else None,
         _now(), current.get("last_event_id")),
    )
    return current


def _insert_event(conn, *, run_id, parent_run_id, session_id, uid, kind, field,
                  value, reason, objection_type, display, model_info, request_id):
    event_id = uuid4().hex
    before = state(conn, session_id, uid)
    keys = {"skill": ("skill", "skill_mode", "skill_note"),
            "reason": ("reason",), "evidence": ("evidence",)}.get(kind)
    previous = {key: before.get(key) for key in keys} if keys else None
    conn.execute(
        "INSERT INTO agent_feedback_events(event_id,run_id,parent_run_id,session_id,uid,kind,field,"
        "objection_type,value_json,reason,display_json,status,model_version,workflow_version,"
        "request_id,created_at,previous_value_json) VALUES(?,?,?,?,?,?,?,?,?,?,?, 'active', ?, ?,?,?,?)",
        (event_id, run_id, parent_run_id, session_id, uid, kind, field, objection_type,
         _dump(value), reason, _dump(display or {}), (model_info or {}).get("version", "unknown"),
         _workflow_version(model_info), request_id, _now(), _dump(previous) if previous is not None else None),
    )
    return event_id


def active_exclusions(conn, session_id, uid):
    rows = conn.execute(
        "SELECT question_id,reason,suggested_skill,focus_note,expected_focus,actual_focus,"
        "feedback_event_id,created_at FROM agent_recommendation_feedback "
        "WHERE session_id=? AND uid=? AND status='active' ORDER BY created_at,question_id",
        (session_id, uid)).fetchall()
    return [dict(row) for row in rows]


def active_changes(conn, session_id, uid):
    changes = []
    for kind in ("skill", "reason", "evidence"):
        row = conn.execute(
            "SELECT * FROM agent_feedback_events WHERE session_id=? AND uid=? AND kind=? "
            "AND status='active' ORDER BY id DESC LIMIT 1", (session_id, uid, kind)).fetchone()
        if row is not None:
            changes.append(_event_dict(row))
    for row in conn.execute(
            "SELECT * FROM agent_feedback_events WHERE session_id=? AND uid=? AND kind='recommendation' "
            "AND status='active' ORDER BY id DESC", (session_id, uid)).fetchall():
        changes.append(_event_dict(row))
    changes.sort(key=lambda item: (item.get("created_at") or "", item.get("event_id") or ""), reverse=True)
    return changes


def event(conn, event_id):
    row = conn.execute("SELECT * FROM agent_feedback_events WHERE event_id=?", (event_id,)).fetchone()
    return _event_dict(row) if row is not None else None


def mark_event_recommendations(conn, event_id, updated):
    conn.execute("UPDATE agent_feedback_events SET recommendation_updated=? WHERE event_id=?",
                 (int(bool(updated)), event_id))


def _event_dict(row, *, compact_display=False):
    display = _load(row["display_json"], {})
    if compact_display and isinstance(display, dict):
        system = display.get("system_suggestion") if isinstance(display.get("system_suggestion"), dict) else {}
        evidence = display.get("evidence") if isinstance(display.get("evidence"), dict) else {}
        display = {
            "system_suggestion": {
                "skill": system.get("skill"), "candidate_only": system.get("candidate_only"),
                "available": system.get("available"),
            },
            "evidence": {
                "status": evidence.get("status"),
                "paragraph_ids": [item.get("paragraph_id") for item in evidence.get("paragraphs") or []
                                  if isinstance(item, dict)],
            },
            "recommendation_ids": [item.get("question_id") for item in display.get("recommendations") or []
                                   if isinstance(item, dict)],
        }
    return {
        "event_id": row["event_id"], "run_id": row["run_id"], "parent_run_id": row["parent_run_id"],
        "session_id": row["session_id"], "uid": row["uid"], "kind": row["kind"],
        "field": row["field"], "objection_type": row["objection_type"],
        "value": _load(row["value_json"], {}), "reason": row["reason"],
        "display": display, "status": row["status"], "withdrawn_by": row["withdrawn_by"],
        "withdrawn_at": row["withdrawn_at"], "model_version": row["model_version"],
        "workflow_version": row["workflow_version"], "request_id": row["request_id"],
        "recommendation_updated": bool(row["recommendation_updated"]),
        "created_at": row["created_at"],
    }


def apply_skill(conn, run_id, parent_run_id, session_id, uid, value, objection_type,
                display, model_info, request_id):
    event_id = _insert_event(
        conn, run_id=run_id, parent_run_id=parent_run_id, session_id=session_id, uid=uid,
        kind="skill", field="skill", value=value, reason=value.get("note"),
        objection_type=objection_type, display=display, model_info=model_info, request_id=request_id)
    _write_state(conn, session_id, uid, {
        "skill": value.get("skill"), "skill_mode": value.get("mode"),
        "skill_note": value.get("note"), "last_event_id": event_id})
    return event_id


def apply_reason(conn, run_id, parent_run_id, session_id, uid, value, objection_type,
                 display, model_info, request_id):
    event_id = _insert_event(
        conn, run_id=run_id, parent_run_id=parent_run_id, session_id=session_id, uid=uid,
        kind="reason", field="reason", value=value, reason=None, objection_type=objection_type,
        display=display, model_info=model_info, request_id=request_id)
    _write_state(conn, session_id, uid, {"reason": value.get("reason"), "last_event_id": event_id})
    return event_id


def apply_evidence(conn, run_id, parent_run_id, session_id, uid, value, objection_type,
                   display, model_info, request_id):
    event_id = _insert_event(
        conn, run_id=run_id, parent_run_id=parent_run_id, session_id=session_id, uid=uid,
        kind="evidence", field="evidence", value=value, reason=value.get("note"),
        objection_type=objection_type, display=display, model_info=model_info, request_id=request_id)
    _write_state(conn, session_id, uid, {"evidence": value, "last_event_id": event_id})
    return event_id


def apply_recommendation(conn, run_id, parent_run_id, session_id, uid, value, objection_type,
                         display, model_info, request_id):
    event_id = _insert_event(
        conn, run_id=run_id, parent_run_id=parent_run_id, session_id=session_id, uid=uid,
        kind="recommendation", field="recommendation", value=value,
        reason=value.get("focus_note") or value.get("note"), objection_type=objection_type,
        display=display, model_info=model_info, request_id=request_id)
    conn.execute(
        "INSERT INTO agent_recommendation_feedback(session_id,uid,question_id,feedback_event_id,"
        "reason,suggested_skill,focus_note,expected_focus,actual_focus,created_at,status,withdrawn_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?, 'active', NULL) "
        "ON CONFLICT(session_id,uid,question_id) DO UPDATE SET "
        "feedback_event_id=excluded.feedback_event_id,reason=excluded.reason,"
        "suggested_skill=excluded.suggested_skill,focus_note=excluded.focus_note,"
        "expected_focus=excluded.expected_focus,actual_focus=excluded.actual_focus,"
        "created_at=excluded.created_at,status='active',withdrawn_at=NULL",
        (session_id, uid, value["question_id"], event_id, value["reason"],
         value.get("suggested_skill"), value.get("focus_note"), value.get("expected_focus"),
         value.get("actual_focus"), _now()))
    _write_state(conn, session_id, uid, {"last_event_id": event_id})
    return event_id


def _restore_field(conn, session_id, uid, field):
    row = conn.execute(
        "SELECT * FROM agent_feedback_events WHERE session_id=? AND uid=? AND kind=? "
        "AND status='active' ORDER BY id DESC LIMIT 1", (session_id, uid, field)).fetchone()
    if row is None:
        # Restore the state before the FIRST event, even if earlier events were
        # withdrawn out of order. Legacy confirmations need not have an event.
        first = conn.execute(
            "SELECT * FROM agent_feedback_events WHERE session_id=? AND uid=? AND kind=? "
            "ORDER BY id LIMIT 1", (session_id, uid, field)).fetchone()
        baseline = _load(first["previous_value_json"], None) if first is not None else None
        if baseline is None:
            # Events produced before this migration recorded their displayed
            # state and often the parent analysis, but no previous-value column.
            shown = _load(first["display_json"], {}) if first is not None else {}
            parent = conn.execute("SELECT analysis_json FROM agent_runs WHERE run_id=?",
                                  (first["parent_run_id"],)).fetchone() if first is not None else None
            original = _load(parent["analysis_json"], {}) if parent is not None else {}
            original.update(shown)
            if field == "skill":
                skill = original.get("confirmed_skill")
                baseline = {"skill": skill, "skill_mode": original.get("user_skill_mode") or ("legacy" if skill else None),
                            "skill_note": original.get("user_skill_note")}
            elif field == "reason":
                baseline = {"reason": original.get("reason")}
            else:
                baseline = {"evidence": original.get("user_evidence")}
        _write_state(conn, session_id, uid, baseline)
        return
    value = _load(row["value_json"], {})
    if field == "skill":
        _write_state(conn, session_id, uid, {
            "skill": value.get("skill"), "skill_mode": value.get("mode"),
            "skill_note": value.get("note")})
    elif field == "reason":
        _write_state(conn, session_id, uid, {"reason": value.get("reason")})
    else:
        _write_state(conn, session_id, uid, {"evidence": value})


def apply_withdraw(conn, run_id, parent_run_id, session_id, uid, value, objection_type,
                   display, model_info, request_id):
    target = conn.execute(
        "SELECT * FROM agent_feedback_events WHERE event_id=? AND session_id=? AND uid=?",
        (value["event_id"], session_id, uid)).fetchone()
    if target is None:
        raise DataError("要撤回的修改不存在。")
    if target["status"] != "active":
        raise DataError("该修改已经撤回。")
    if target["kind"] == "withdraw":
        raise DataError("撤回记录不能再次撤回。")
    withdrawn_id = uuid4().hex
    now = _now()
    conn.execute(
        "INSERT INTO agent_feedback_events(event_id,run_id,parent_run_id,session_id,uid,kind,field,"
        "objection_type,value_json,reason,display_json,status,withdrawn_by,withdrawn_at,"
        "model_version,workflow_version,request_id,created_at) "
        "VALUES(?,?,?,?,?, 'withdraw',?,NULL,?,?,?, 'active',NULL,NULL,?,?,?,?)",
        (withdrawn_id, run_id, parent_run_id, session_id, uid, target["field"],
         _dump({"withdrawn_event_id": target["event_id"], "withdrawn_kind": target["kind"]}),
         "撤回修改", target["display_json"], (model_info or {}).get("version", "unknown"),
         _workflow_version(model_info), request_id, now))
    conn.execute("UPDATE agent_feedback_events SET status='withdrawn',withdrawn_by=?,withdrawn_at=? "
                 "WHERE event_id=?", (withdrawn_id, now, target["event_id"]))
    if target["kind"] == "recommendation":
        conn.execute("UPDATE agent_recommendation_feedback SET status='withdrawn',withdrawn_at=? "
                     "WHERE feedback_event_id=?", (now, target["event_id"]))
    else:
        _restore_field(conn, session_id, uid, target["kind"])
    _write_state(conn, session_id, uid, {"last_event_id": withdrawn_id})
    return withdrawn_id


def fingerprint(session_id, uid, kind, payload):
    canonical = json.dumps([session_id, uid, kind, payload], ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_request(conn, request_id):
    row = conn.execute("SELECT * FROM agent_requests WHERE request_id=?", (request_id,)).fetchone()
    if row is None:
        return None
    return {"request_id": row["request_id"], "fingerprint": row["fingerprint"],
            "run_id": row["run_id"], "response": _load(row["response_json"], {})}


def save_request(conn, request_id, request_fingerprint, run_id, response):
    conn.execute(
        "INSERT INTO agent_requests(request_id,fingerprint,run_id,response_json,created_at) "
        "VALUES(?,?,?,?,?)",
        (request_id, request_fingerprint, run_id, _dump(response), _now()))


def practice(conn, run_id, uid, request_id):
    if not isinstance(request_id, str) or not 8 <= len(request_id) <= 128:
        raise DataError('缺少有效的练习请求标识。')
    previous = conn.execute('SELECT * FROM agent_practice_links WHERE request_id=?', (request_id,)).fetchone()
    if previous:
        if previous['run_id'] != run_id or previous['uid'] != uid:
            raise DataError('请求标识已用于另一条练习。')
        return {'session_id': previous['session_id'], 'link_id': previous['link_id'], 'already_created': True}
    run = conn.execute('SELECT * FROM agent_runs WHERE run_id=?', (run_id,)).fetchone()
    if run is None:
        raise DataError('分析记录不存在，请重新加载分析。')
    analysis = json.loads(run['analysis_json'])
    if analysis['requires_confirmation']:
        raise DataError('请先确认技能。')
    saved = conn.execute('SELECT 1 FROM reading_agent_feedback WHERE session_id=? AND uid=?',
                         (run['session_id'], run['uid'])).fetchone()
    if saved is not None:
        current = state(conn, run['session_id'], run['uid'])
        if current['skill'] is None and (current['skill_mode'] == 'defer' or analysis.get('confirmed_skill') is not None):
            raise DataError('当前技能尚未确认，请刷新分析并确认后再开始练习。')
        if current['skill'] is not None and current['skill'] != analysis['effective_skill']:
            raise DataError('技能选择已变化，请刷新分析后使用当前推荐。')
    if any(item['question_id'] == uid for item in active_exclusions(conn, run['session_id'], run['uid'])):
        raise DataError('这道推荐已被排除，请刷新分析后选择其他练习。')
    selected = next((q for q in analysis['recommendations'] if q['question_id'] == uid), None)
    if selected is None:
        raise DataError('该题不属于本次推荐列表。')
    question = conn.execute('SELECT paper_id,answer,status FROM questions WHERE uid=?', (uid,)).fetchone()
    if question is None or not question['answer'] or question['status'] != 'ok':
        raise DataError('推荐题目已不可用，请刷新分析。')
    cur = conn.execute('INSERT INTO sessions(paper_id,mode,scope_json,session_key) VALUES(?,?,?,?)',
                       (question['paper_id'], 'redo', json.dumps([uid]), str(uuid4())))
    session_id, link_id = cur.lastrowid, uuid4().hex
    conn.execute('INSERT INTO agent_practice_links(link_id,request_id,run_id,uid,target_skill,candidate_skill,session_id) VALUES(?,?,?,?,?,?,?)',
                 (link_id, request_id, run_id, uid, analysis['effective_skill'], selected.get('predicted_skill', selected['skill']), session_id))
    conn.execute('INSERT INTO agent_steps(run_id,step,status,payload_json) VALUES(?,?,?,?)',
                 (run_id, 'practice', 'started', _dump({'session_id': session_id, 'uid': uid, 'link_id': link_id})))
    return {'session_id': session_id, 'link_id': link_id, 'already_created': False}


def history(conn, session_id):
    # Reconcile against the original app's committed grading result; never regrade it.
    for link in conn.execute("SELECT * FROM agent_practice_links WHERE completed_at IS NULL").fetchall():
        session = conn.execute("SELECT submitted_at,result_json FROM sessions WHERE id=?",
                               (link["session_id"],)).fetchone()
        if session is None or not session["submitted_at"]:
            continue
        detail = json.loads(session["result_json"] or "{}").get("detail", {}).get(link["uid"], {})
        verdict = detail.get("verdict", "unavailable")
        if verdict not in ("correct", "wrong", "unanswered", "no_key"):
            verdict = "unavailable"
        conn.execute("UPDATE agent_practice_links SET completed_at=?,verdict=?,assisted=? WHERE link_id=?",
                     (session["submitted_at"], verdict, int(bool(detail.get("revealed"))), link["link_id"]))
        conn.execute("INSERT INTO agent_steps(run_id,step,status,payload_json) VALUES(?,?,?,?)",
                     (link["run_id"], "practice_result", verdict, _dump(
                         {"session_id": link["session_id"], "uid": link["uid"],
                          "verdict": verdict, "assisted": bool(detail.get("revealed"))})))
    links = [dict(row) for row in conn.execute(
        "SELECT l.*,r.session_id AS source_session_id FROM agent_practice_links l "
        "JOIN agent_runs r ON r.run_id=l.run_id "
        "WHERE l.session_id=? OR r.session_id=? ORDER BY l.created_at DESC,l.link_id DESC LIMIT 30",
        (session_id, session_id))]
    runs = [dict(row) for row in conn.execute(
        "SELECT run_id,parent_run_id,uid,model_version,workflow_version,confirmed_skill,"
        "self_report_reason,created_at,run_kind,request_id FROM agent_runs WHERE session_id=? "
        "ORDER BY created_at DESC,run_id DESC LIMIT 30", (session_id,))]
    events = [_event_dict(row, compact_display=True) for row in conn.execute(
        "SELECT * FROM agent_feedback_events WHERE session_id=? ORDER BY id DESC LIMIT 50",
        (session_id,)).fetchall()]
    recent = conn.execute("SELECT * FROM agent_practice_links WHERE completed_at IS NOT NULL "
                          "ORDER BY completed_at DESC,link_id DESC LIMIT 20").fetchall()
    stats = {}
    for row in recent:
        skill = row["candidate_skill"]
        st = stats.setdefault(skill, {"independent_correct": 0, "independent_wrong": 0,
                                      "assisted": 0, "ungraded": 0})
        if row["assisted"]:
            st["assisted"] += 1
        elif row["verdict"] in ("correct", "wrong"):
            st["independent_" + row["verdict"]] += 1
        else:
            st["ungraded"] += 1
    counts = {
        "analysis_views": conn.execute(
            "SELECT count(*) FROM agent_runs WHERE session_id=? AND run_kind='view'",
            (session_id,)).fetchone()[0],
        "feedback_events": conn.execute(
            "SELECT count(*) FROM agent_feedback_events WHERE session_id=?",
            (session_id,)).fetchone()[0],
        "withdrawn_events": conn.execute(
            "SELECT count(*) FROM agent_feedback_events WHERE session_id=? AND kind!='withdraw' "
            "AND status='withdrawn'", (session_id,)).fetchone()[0],
    }
    return {
        "runs": runs, "practice_links": links, "recent_by_predicted_skill": stats,
        "feedback_events": events, "counts": counts,
        "counts_basis": "本版本起；刷新产生的分析记录与提交的反馈分别计数。",
        "note": ("最近20次专项练习，按推荐题当时的预测技能统计；查看答案后的作答单列，"
                 "不表示能力掌握或提分。分析查看次数不等于反馈次数，反馈修改率也不等于模型错误率。"),
        "identity_scope": "single_local_user",
    }


def feedback_stats(conn):
    """Compact aggregate for later data review; not a model error rate."""
    rows = conn.execute(
        "SELECT kind,objection_type,status,count(*) AS n FROM agent_feedback_events "
        "GROUP BY kind,objection_type,status ORDER BY n DESC").fetchall()
    total = conn.execute("SELECT count(*) FROM agent_feedback_events").fetchone()[0]
    withdrawn = conn.execute(
        "SELECT count(*) FROM agent_feedback_events WHERE kind!='withdraw' AND status='withdrawn'"
    ).fetchone()[0]
    recommendation_updates = conn.execute(
        "SELECT count(*) FROM agent_feedback_events WHERE recommendation_updated=1"
    ).fetchone()[0]
    return {
        "total_events": total, "withdrawn_events": withdrawn,
        "events_that_updated_recommendations": recommendation_updates,
        "breakdown": [dict(row) for row in rows],
        "warning": "反馈数量与修改率只用于定位问题，不能直接当作模型错误率。",
    }
