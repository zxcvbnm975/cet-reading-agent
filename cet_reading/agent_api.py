"""Register the extension without changing upstream grading or session history."""
import json
import sqlite3
from contextlib import closing
from uuid import uuid4

from . import agent_history
from . import feedback as feedback_rules
from .data import DataError
from .study import SKILL_NAMES

SKILL_LABELS = dict(SKILL_NAMES)


def install(app, db, study, model_info, model_error=None):
    from fastapi import HTTPException
    from pydantic import BaseModel, Field

    with closing(db.connect()) as conn, conn:
        agent_history.init(conn)

    class Query(BaseModel):
        session_id: int
        uid: str
        skill: str | None = None
        reason: str | None = None
        parent_run_id: str | None = None

    class Feedback(BaseModel):
        session_id: int
        uid: str
        request_id: str = Field(min_length=8, max_length=128)
        parent_run_id: str | None = None
        kind: str
        payload: dict = Field(default_factory=dict)

    class Practice(BaseModel):
        run_id: str
        uid: str
        request_id: str = Field(min_length=8, max_length=128)

    def result_object(text):
        try:
            value = json.loads(text or '{}')
            if not isinstance(value, dict) or not isinstance(value.get('detail', {}), dict):
                raise ValueError('invalid result structure')
            return value
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, detail='练习记录数据异常，暂时无法读取专项分析。') from exc

    def seen_uids(conn, session_id, uid):
        seen, skipped = {uid}, 0
        for row in conn.execute('SELECT result_json FROM sessions WHERE submitted_at IS NOT NULL'):
            try:
                details = result_object(row['result_json']).get('detail', {})
            except HTTPException:
                skipped += 1
                continue
            seen.update(key for key, item in details.items()
                        if isinstance(item, dict) and (item.get('choice') or item.get('revealed')))
        seen.update(row['uid'] for row in conn.execute('SELECT uid FROM agent_practice_links'))
        warnings = ([f'有{skipped}条历史记录暂时无法读取，已跳过；已做题过滤可能不完整。']
                    if skipped else [])
        return seen, warnings

    def question_context(conn, session_id, uid):
        if study is None:
            raise HTTPException(503, detail='专项分析模型暂不可用，请检查启动信息后重试。原有练习仍可使用。')
        current = conn.execute('SELECT result_json FROM sessions WHERE id=? AND submitted_at IS NOT NULL',
                               (session_id,)).fetchone()
        result = result_object(current['result_json']) if current else {}
        detail = result.get('detail', {}).get(uid, {})
        if (not isinstance(detail, dict) or detail.get('verdict') != 'wrong'
                or uid not in study.questions or study.questions[uid]['status'] != 'reviewed'):
            raise HTTPException(404, detail='交卷后可分析有完整材料的四级阅读错题。')
        if uid in getattr(study, 'reserved_question_ids', set()):
            raise HTTPException(404, detail='这道题暂未开放专项分析，可继续原有练习。')

    def current_analysis(conn, session_id, uid, seen, warnings=None):
        saved = agent_history.state(conn, session_id, uid)
        exclusions = [row['question_id'] for row in agent_history.active_exclusions(conn, session_id, uid)]
        analysis = study.analyze(
            uid, saved['skill'], saved['reason'], seen, excluded=exclusions,
            evidence=saved['evidence'], skill_mode=saved['skill_mode'], skill_note=saved['skill_note'])
        analysis['history_warnings'] = warnings or []
        analysis['user_state'] = {
            'skill': saved['skill'], 'skill_mode': saved['skill_mode'], 'skill_note': saved['skill_note'],
            'reason': saved['reason'], 'evidence': saved['evidence'],
            'recommendation_exclusions': agent_history.active_exclusions(conn, session_id, uid),
            'updated_at': saved['updated_at'],
        }
        active = agent_history.active_changes(conn, session_id, uid)
        analysis['active_changes'] = active
        analysis['recommendation_updated'] = any(
            item.get('recommendation_updated') for item in active
            if item.get('kind') in ('skill', 'recommendation'))
        return analysis

    def article(uid):
        return study.article(uid)

    def parent_analysis(conn, parent_run_id, session_id, uid):
        if parent_run_id:
            row = conn.execute('SELECT * FROM agent_runs WHERE run_id=?', (parent_run_id,)).fetchone()
            if row is None or row['session_id'] != session_id or row['uid'] != uid:
                raise DataError('原分析记录不存在或不属于这道题。')
            return json.loads(row['analysis_json'] or '{}')
        row = conn.execute('SELECT * FROM agent_runs WHERE session_id=? AND uid=? '
                           'ORDER BY created_at DESC,rowid DESC LIMIT 1', (session_id, uid)).fetchone()
        return json.loads(row['analysis_json'] or '{}') if row is not None else None

    def display_snapshot(analysis):
        analysis = analysis or {}
        return {
            'predicted_skill': analysis.get('predicted_skill'),
            'prediction_source': analysis.get('prediction_source'),
            'system_suggestion': analysis.get('system_suggestion'),
            'confirmation_candidates': analysis.get('confirmation_candidates'),
            'confirmation_reasons': analysis.get('confirmation_reasons'),
            'evidence': analysis.get('evidence'),
            'recommendations': analysis.get('recommendations'),
            'effective_skill': analysis.get('effective_skill'),
            'confirmed_skill': analysis.get('confirmed_skill'),
            'requires_confirmation': analysis.get('requires_confirmation'),
            'reason': analysis.get('reason'),
            'user_skill_mode': analysis.get('user_skill_mode'),
        }

    def original_prediction(analysis):
        return {key: analysis.get(key) for key in
                ('predicted_skill', 'prediction_source', 'scores', 'model_predicted_skill')}

    def paragraph_numbers(ids):
        numbers = []
        for item in ids or []:
            if isinstance(item, str) and item.startswith('p') and item[1:].isdigit():
                numbers.append(str(int(item[1:])))
        return '、'.join(numbers)

    def evidence_label(value):
        if not value:
            return '未补充'
        if value.get('scope') == 'global':
            return '需要结合全文'
        if value.get('scope') == 'not_found':
            return '暂时找不到依据'
        return '第 ' + paragraph_numbers(value.get('paragraph_ids')) + ' 段'

    def recommendation_ids(analysis):
        return [item['question_id'] for item in analysis.get('recommendations') or []
                if isinstance(item, dict) and item.get('question_id')]

    def recommendation_notice(old_ids, new_ids, removed):
        added = [key for key in new_ids if key not in old_ids]
        if new_ids and len(new_ids) >= len(old_ids):
            return '已移除该推荐，补充了另一道练习。', added[0] if added else None
        if new_ids:
            return f'当前候选不足，已保留其余{len(new_ids)}道练习。', added[0] if added else None
        return '已移除该推荐；当前没有更多可用练习。', None

    def response_object(analysis, run_id, notice, extra=None):
        system = analysis.get('system_suggestion') or {}
        summary = {
            'system_skill': system.get('skill'),
            'system_skill_label': system.get('label'),
            'user_skill': analysis.get('confirmed_skill'),
            'user_skill_label': SKILL_LABELS.get(analysis.get('confirmed_skill') or ''),
            'user_skill_mode': analysis.get('user_skill_mode'),
            'user_evidence': analysis.get('user_evidence'),
            'user_evidence_label': evidence_label(analysis.get('user_evidence')),
            'recommendation_updated': bool((extra or {}).get('recommendations_updated')),
        }
        payload = {
            **analysis, 'model_info': model_info, 'run_id': run_id,
            'article': article(analysis['_question_id']) if '_question_id' in analysis else None,
            'notice': notice, 'change_summary': summary,
        }
        payload.pop('_question_id', None)
        if extra:
            payload.update(extra)
        return payload

    def analyze(query: Query):
        if {'skill', 'reason'} & query.model_fields_set:
            raise HTTPException(422, detail='页面版本已更新，请刷新后使用新的技能确认按钮。')
        with closing(db.connect()) as conn, conn:
            question_context(conn, query.session_id, query.uid)
            seen, warnings = seen_uids(conn, query.session_id, query.uid)
            analysis = current_analysis(conn, query.session_id, query.uid, seen, warnings)
            analysis['_question_id'] = query.uid
            run_id = agent_history.record(conn, query.session_id, query.uid, analysis, model_info,
                                          run_kind='view')
            return response_object(analysis, run_id, None)

    def feedback(query: Feedback):
        with closing(db.connect()) as conn:
            try:
                conn.execute('BEGIN IMMEDIATE')
                question_context(conn, query.session_id, query.uid)
                if query.kind not in feedback_rules.FEEDBACK_KINDS:
                    raise DataError('未知的反馈类型。')
                fingerprint = agent_history.fingerprint(
                    query.session_id, query.uid, query.kind, query.payload)
                previous = agent_history.get_request(conn, query.request_id)
                if previous is not None:
                    if previous['fingerprint'] != fingerprint:
                        raise DataError('反馈请求标识已用于另一条反馈。')
                    return {**previous['response'], 'already_processed': True}
                seen, warnings = seen_uids(conn, query.session_id, query.uid)
                displayed_analysis = parent_analysis(
                    conn, query.parent_run_id, query.session_id, query.uid)
                if displayed_analysis is None:
                    displayed_analysis = current_analysis(conn, query.session_id, query.uid, seen, warnings)
                display = display_snapshot(displayed_analysis)
                paragraphs = study.passages[study.questions[query.uid]['passage_id']]['paragraphs']
                field, value, objection = feedback_rules.validate(
                    query.kind, query.payload, display=display, paragraphs=paragraphs)
                target = None
                if query.kind == 'withdraw':
                    target = agent_history.event(conn, value['event_id'])
                    if target is None or target['session_id'] != query.session_id or target['uid'] != query.uid:
                        raise DataError('要撤回的修改不存在。')
                run_id = uuid4().hex
                agent_history.insert_run(
                    conn, run_id, query.session_id, query.uid, model_info,
                    parent_run_id=query.parent_run_id,
                    original=original_prediction(displayed_analysis),
                    run_kind=query.kind, request_id=query.request_id,
                    display=display, change={'kind': query.kind, 'value': value})
                if query.kind == 'skill':
                    event_id = agent_history.apply_skill(
                        conn, run_id, query.parent_run_id, query.session_id, query.uid,
                        value, objection, display, model_info, query.request_id)
                elif query.kind == 'reason':
                    event_id = agent_history.apply_reason(
                        conn, run_id, query.parent_run_id, query.session_id, query.uid,
                        value, objection, display, model_info, query.request_id)
                elif query.kind == 'evidence':
                    event_id = agent_history.apply_evidence(
                        conn, run_id, query.parent_run_id, query.session_id, query.uid,
                        value, objection, display, model_info, query.request_id)
                elif query.kind == 'recommendation':
                    event_id = agent_history.apply_recommendation(
                        conn, run_id, query.parent_run_id, query.session_id, query.uid,
                        value, objection, display, model_info, query.request_id)
                else:
                    event_id = agent_history.apply_withdraw(
                        conn, run_id, query.parent_run_id, query.session_id, query.uid,
                        value, objection, display, model_info, query.request_id)
                analysis = current_analysis(conn, query.session_id, query.uid, seen, warnings)
                analysis['_question_id'] = query.uid
                old_ids = recommendation_ids(displayed_analysis)
                new_ids = recommendation_ids(analysis)
                extra = {'removed_question_id': None, 'added_question_id': None,
                         'recommendations_updated': old_ids != new_ids}
                if query.kind == 'recommendation':
                    notice, added = recommendation_notice(old_ids, new_ids, value['question_id'])
                    extra.update({'removed_question_id': value['question_id'],
                                  'added_question_id': added})
                elif query.kind == 'skill':
                    extra['recommendations_updated'] = old_ids != new_ids
                    if value['mode'] == 'defer':
                        notice = '已保留未确认状态；本次暂不生成推荐，可继续回看原文。'
                    else:
                        notice = f"已按“{SKILL_LABELS[value['skill']]}”更新本次训练目标和推荐。"
                        if objection:
                            notice += '已记录技能判断异议。'
                elif query.kind == 'reason':
                    notice = (f"已记录做题错因：{value['reason']}。做题错因与系统异议分开保存。"
                              if value['reason'] else '已清除做题错因。')
                elif query.kind == 'evidence':
                    notice = (f"已记录你补充的依据：{evidence_label(value)}。"
                              '依据纠正不会自动修改技能判断。')
                else:
                    target_kind = target['kind'] if target else 'skill'
                    if target_kind == 'recommendation':
                        old_q = (target or {}).get('value', {}).get('question_id')
                        restored = old_q in new_ids if old_q else False
                        notice = ('已撤销推荐排除，原推荐已恢复。' if restored
                                  else f'已撤销推荐排除；当前展示{len(new_ids)}道练习。')
                        extra['added_question_id'] = old_q if restored else None
                    elif target_kind == 'skill':
                        current = SKILL_LABELS.get(analysis.get('confirmed_skill') or '')
                        notice = (f'已撤回技能修改；当前为“{current}”。' if current
                                  else '已撤回技能修改；当前未确认。')
                    elif target_kind == 'reason':
                        notice = '已撤回做题错因。'
                    else:
                        notice = '已撤回依据补充。'
                analysis['recommendation_updated'] = extra['recommendations_updated']
                agent_history.mark_event_recommendations(conn, event_id, extra['recommendations_updated'])
                agent_history.finish_run(conn, run_id, analysis)
                agent_history.add_step(conn, run_id, 'feedback', 'complete', {
                    'kind': query.kind, 'value': value, 'event_id': event_id,
                    'notice': notice, 'recommendation_updated': extra['recommendations_updated'],
                })
                response = response_object(analysis, run_id, notice, extra)
                response['event_id'] = event_id
                agent_history.save_request(conn, query.request_id, fingerprint, run_id, response)
                conn.commit()
                return response
            except HTTPException:
                conn.rollback()
                raise
            except (DataError, ValueError, sqlite3.IntegrityError) as exc:
                conn.rollback()
                raise HTTPException(422, detail=str(exc)) from exc

    def practice(query: Practice):
        with closing(db.connect()) as conn:
            try:
                conn.execute('BEGIN IMMEDIATE')
                result = agent_history.practice(conn, query.run_id, query.uid, query.request_id)
                conn.commit()
                return result
            except DataError as exc:
                conn.rollback()
                raise HTTPException(422, detail=str(exc)) from exc

    def history(session_id: int):
        with closing(db.connect()) as conn, conn:
            if conn.execute('SELECT id FROM sessions WHERE id=?', (session_id,)).fetchone() is None:
                raise HTTPException(404, detail='练习记录不存在。')
            try:
                return agent_history.history(conn, session_id)
            except (DataError, ValueError, TypeError) as exc:
                raise HTTPException(422, detail='训练记录数据异常，暂时无法汇总。') from exc

    def feedback_stats():
        with closing(db.connect()) as conn, conn:
            return agent_history.feedback_stats(conn)

    def trace(run_id: str):
        with closing(db.connect()) as conn:
            row = conn.execute('SELECT * FROM agent_runs WHERE run_id=?', (run_id,)).fetchone()
            if row is None:
                raise HTTPException(404, detail='分析记录不存在。')
            return {'run': dict(row), 'steps': [dict(s) for s in conn.execute(
                'SELECT * FROM agent_steps WHERE run_id=? ORDER BY id', (run_id,))]}

    def status():
        return {**model_info, 'available': study is not None, 'error': model_error,
                'feedback_schema': 'feedback-v1'}

    for path, endpoint, methods in (
        ('analyze', analyze, ['POST']), ('feedback', feedback, ['POST']),
        ('practice', practice, ['POST']), ('history', history, ['GET']),
        ('feedback-stats', feedback_stats, ['GET']),
        ('runs/{run_id}', trace, ['GET']), ('model', status, ['GET']),
    ):
        app.add_api_route('/api/reading-agent/' + path, endpoint, methods=methods)
        route = app.router.routes.pop()
        index = next((i for i, r in enumerate(app.router.routes) if r.name == 'static'), len(app.router.routes))
        app.router.routes.insert(index, route)
