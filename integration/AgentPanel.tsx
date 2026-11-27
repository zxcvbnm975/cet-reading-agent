import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'

const skills = {
  detail: '细节理解',
  inference: '推理判断',
  main_idea: '主旨概括',
  vocabulary: '词义理解',
} as const
type Skill = keyof typeof skills
const skillKeys = Object.keys(skills) as Skill[]
const skillHelp: Record<Skill, string> = {
  detail: '理解原文明说的事实、关系或同义改写。',
  inference: '结合原文推出没有直接说出的结论。',
  main_idea: '概括指定段落或全文的中心意思。',
  vocabulary: '根据上下文判断指定词语或指代的含义。',
}
const mistakeReasons = ['找错依据', '句子没理解', '选项理解偏差', '不确定'] as const
type MistakeReason = typeof mistakeReasons[number]
const mistakeReasonSet = new Set<string>(mistakeReasons)
const legacyReasons = new Set(['定位错误'])
const focusOptions = ['定位事实或结果', '理解原因、目的或建议', '推导隐含结论', '概括主旨', '理解词义或指代']
const recommendationReasonLabels: Record<string, string> = {
  skill_mismatch: '考查技能不同',
  focus_mismatch: '技能相同，但练习重点不同',
  already_done: '这道题已做过',
}
const eventLabels: Record<string, string> = {
  skill: '技能确认',
  reason: '做题错因',
  evidence: '依据补充',
  recommendation: '推荐反馈',
  withdraw: '撤回',
}

function isMistakeReason(value: string | null | undefined): value is MistakeReason {
  return !!value && mistakeReasonSet.has(value)
}

type OperationHint = { operation?: string; label: string; scope: string; human_verified?: boolean }
type Candidate = { skill: Skill; model_reference_score: number; explanation: string }
type SystemSuggestion = {
  skill: Skill | null
  label: string
  available: boolean
  candidate_only: boolean
  source?: string
  explanation?: string
  rule_cue?: string | null
  reasons: string[]
  candidates: Candidate[]
}
type Paragraph = { paragraph_id: string; text: string }
type EvidenceScope = 'paragraphs' | 'global' | 'not_found'
type UserEvidence = { scope: EvidenceScope; paragraph_ids: string[]; note: string | null; updated_at?: string }
type Recommendation = {
  question_id: string
  stem: string
  title: string
  skill: Skill
  target_skill?: Skill
  supplementary?: boolean
  reason?: string
  operation_hint?: OperationHint
  operation_match?: boolean
}
type ActiveChange = {
  event_id: string
  kind: 'skill' | 'reason' | 'evidence' | 'recommendation' | 'withdraw'
  field: string
  objection_type: string | null
  value: any
  reason: string | null
  display: any
  status: string
  created_at: string
}
type Exclusion = {
  question_id: string
  reason: string
  suggested_skill?: string | null
  focus_note?: string | null
  expected_focus?: string | null
  actual_focus?: string | null
  feedback_event_id: string
  created_at: string
}
type Analysis = {
  run_id: string
  model_info: {
    version: string
    training_kind: string
    training_questions: number
    annotation_provenance: string
    training_exams?: string[]
    release?: { id: string; registered: boolean; independent_human_evaluation: string }
  }
  predicted_skill: Skill
  confirmed_skill: Skill | null
  needs_confirmation: boolean
  requires_confirmation: boolean
  confirmation_reasons: string[]
  history_warnings?: string[]
  confirmation_candidates: Candidate[]
  prediction_source?: string
  rule_cue?: string | null
  system_suggestion?: SystemSuggestion
  user_skill_mode?: string | null
  user_skill_note?: string | null
  user_evidence?: UserEvidence | null
  user_state?: {
    skill: Skill | null
    skill_mode: string | null
    skill_note: string | null
    reason: string | null
    evidence: UserEvidence | null
    recommendation_exclusions: Exclusion[]
  }
  active_changes?: ActiveChange[]
  excluded_question_ids?: string[]
  operation_hint?: OperationHint
  learning_guidance?: string
  reason: string | null
  scores: Record<Skill, number>
  evidence: { status: string; note?: string; paragraphs: Paragraph[] }
  recommendation_meta?: { note?: string; user_excluded?: number }
  recommendations: Recommendation[]
  article?: { paragraphs: Paragraph[]; count: number } | null
  notice?: string | null
  recommendation_updated?: boolean
  added_question_id?: string | null
  removed_question_id?: string | null
  change_summary?: Record<string, any>
  event_id?: string
}

type RecReason = 'skill_mismatch' | 'focus_mismatch' | 'already_done'
type RecDraft = { questionId: string; reason: RecReason | ''; skill: Skill | ''; focus: string; note: string }

function systemOf(analysis: Analysis): SystemSuggestion {
  if (analysis.system_suggestion) return analysis.system_suggestion
  const first = analysis.confirmation_candidates?.[0]
  const skill = first?.skill || analysis.predicted_skill
  return {
    skill, label: skills[skill],
    available: analysis.prediction_source !== 'rule_abstention',
    candidate_only: analysis.prediction_source === 'rule_abstention',
    source: analysis.prediction_source,
    reasons: analysis.confirmation_reasons || [],
    candidates: analysis.confirmation_candidates || [],
  }
}

function paragraphNumber(paragraphId: string) {
  const match = /^p(\d+)$/.exec(paragraphId)
  return match ? Number(match[1]) : null
}

function paragraphLabel(ids: string[]) {
  return ids.map(paragraphNumber).filter((value): value is number => value !== null).join('、')
}

function evidenceLabel(value: UserEvidence | null | undefined) {
  if (!value) return ''
  if (value.scope === 'global') return '需要结合全文'
  if (value.scope === 'not_found') return '暂时找不到依据'
  return `第 ${paragraphLabel(value.paragraph_ids)} 段`
}

function preview(text: string, limit = 150) {
  const clean = text.replace(/\s+/g, ' ').trim()
  return clean.length > limit ? clean.slice(0, limit) + '…' : clean
}

function jumpToParagraph(paragraphId: string) {
  const number = paragraphNumber(paragraphId)
  if (number === null) return
  const target = document.getElementById('study-paragraph-' + number)
  target?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  target?.animate(
    [{ backgroundColor: 'var(--primary-soft-2)' }, { backgroundColor: 'transparent' }],
    1600,
  )
}

function skillModeLabel(mode: string | null | undefined) {
  if (mode === 'adopt') return '采用系统建议'
  if (mode === 'choose') return '自行修改'
  if (mode === 'defer') return '暂时无法判断'
  if (mode === 'legacy') return '旧记录'
  return ''
}

export default function AgentPanel({ sessionId, uid }: { sessionId: number; uid: string }) {
  const navigate = useNavigate()
  const [result, setResult] = useState<Analysis>()
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [reasonDraft, setReasonDraft] = useState<MistakeReason | ''>('')
  const [skillEditor, setSkillEditor] = useState(false)
  const [skillDraft, setSkillDraft] = useState<Skill | ''>('')
  const [skillNote, setSkillNote] = useState('')
  const [evidenceEditor, setEvidenceEditor] = useState(false)
  const [evidenceScope, setEvidenceScope] = useState<EvidenceScope>('paragraphs')
  const [evidencePick, setEvidencePick] = useState<string[]>([])
  const [evidenceNote, setEvidenceNote] = useState('')
  const [recDraft, setRecDraft] = useState<RecDraft | null>(null)
  const [highlight, setHighlight] = useState('')
  const requestSequence = useRef(0)
  const lock = useRef(false)
  const pendingRequest = useRef<{ key: string; id: string } | null>(null)
  const practiceRequests = useRef<Record<string, string>>({})
  useEffect(() => {
    setResult(undefined)
    setNotice('')
    setError('')
    setSkillEditor(false)
    setEvidenceEditor(false)
    setRecDraft(null)
    return () => { requestSequence.current++ }
  }, [sessionId, uid])

  function syncFrom(data: Analysis) {
    setReasonDraft(isMistakeReason(data.reason) ? data.reason : '')
    setSkillEditor(false)
    setSkillDraft('')
    setSkillNote('')
    setEvidenceEditor(false)
    setEvidenceScope(data.user_evidence?.scope || 'paragraphs')
    setEvidencePick(data.user_evidence?.paragraph_ids || [])
    setEvidenceNote(data.user_evidence?.note || '')
    setRecDraft(null)
  }

  async function load() {
    const request = ++requestSequence.current
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const data = await api<Analysis>('/api/reading-agent/analyze', {
        method: 'POST', body: JSON.stringify({ session_id: sessionId, uid }),
      })
      if (request !== requestSequence.current) return
      setResult(data)
      setNotice(data.notice || '')
      setHighlight('')
      syncFrom(data)
    } catch (cause) {
      if (request === requestSequence.current) setError(cause instanceof Error ? cause.message : '无法加载专项分析。')
    } finally {
      if (request === requestSequence.current) setBusy(false)
    }
  }

  async function submit(kind: string, payload: object) {
    if (!result || lock.current) return
    lock.current = true
    setBusy(true)
    setError('')
    try {
      const key = JSON.stringify([result.run_id, kind, payload])
      if (pendingRequest.current?.key !== key) pendingRequest.current = { key, id: crypto.randomUUID() }
      const data = await api<Analysis>('/api/reading-agent/feedback', {
        method: 'POST',
        body: JSON.stringify({
          session_id: sessionId, uid, request_id: pendingRequest.current.id,
          parent_run_id: result.run_id, kind, payload,
        }),
      })
      pendingRequest.current = null
      setResult(data)
      syncFrom(data)
      setNotice(data.notice || '')
      setHighlight(kind === 'recommendation' ? (data.added_question_id || '') : '')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '无法保存这次反馈。')
    } finally {
      setBusy(false)
      lock.current = false
    }
  }

  async function practice(questionId: string) {
    if (!result) return
    setBusy(true)
    setError('')
    try {
      const key = result.run_id + ':' + questionId
      practiceRequests.current[key] ||= crypto.randomUUID()
      const next = await api<{ session_id: number }>('/api/reading-agent/practice', {
        method: 'POST', body: JSON.stringify({ run_id: result.run_id, uid: questionId, request_id: practiceRequests.current[key] }),
      })
      navigate('/practice/' + next.session_id)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '无法开始专项练习。')
    } finally {
      setBusy(false)
    }
  }

  const system = result ? systemOf(result) : null
  const activeChanges = result?.active_changes || []
  const skillChange = activeChanges.find(item => item.kind === 'skill')
  const reasonChange = activeChanges.find(item => item.kind === 'reason')
  const evidenceChange = activeChanges.find(item => item.kind === 'evidence')
  const exclusions = result?.user_state?.recommendation_exclusions || []
  const articleParagraphs = result?.article?.paragraphs || []

  function openSkillEditor() {
    setSkillDraft(result?.confirmed_skill || '')
    setSkillNote(result?.user_skill_note || '')
    setSkillEditor(true)
    document.getElementById('agent-skill-confirmation')?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }

  function openEvidenceEditor() {
    const current = result?.user_evidence
    setEvidenceScope(current?.scope || 'paragraphs')
    setEvidencePick(current?.paragraph_ids || [])
    setEvidenceNote(current?.note || '')
    setEvidenceEditor(true)
    document.getElementById('agent-evidence')?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }

  function submitEvidence() {
    void submit('evidence', {
      scope: evidenceScope,
      paragraph_ids: evidenceScope === 'paragraphs' ? evidencePick : [],
      note: evidenceNote || null,
    })
  }

  function submitRecommendation(draft: RecDraft) {
    if (!draft.reason) return
    const payload: Record<string, any> = { question_id: draft.questionId, reason: draft.reason, note: draft.note || null }
    if (draft.reason === 'skill_mismatch') payload.suggested_skill = draft.skill
    if (draft.reason === 'focus_mismatch') payload.expected_focus = draft.focus || null
    void submit('recommendation', payload)
  }

  function focusRecommendation() {
    if (!result?.recommendations.length) {
      setNotice('当前没有推荐练习可反馈；先确认技能或刷新分析。')
      return
    }
    const first = result.recommendations[0]
    setRecDraft({ questionId: first.question_id, reason: 'already_done', skill: '', focus: '', note: '' })
    document.getElementById('agent-recommendations')?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }

  const savedReason = result?.reason || ''
  const reasonDirty = reasonDraft !== savedReason

  return <section className="card" aria-label="四级阅读错题专项训练" style={{ padding: '1rem' }}>
    <button className="ghost" type="button" disabled={busy} onClick={() => void load()}>
      {busy ? '处理中…' : result ? '刷新四级阅读专项训练' : '四级阅读错题专项训练'}
    </button>
    {error && <p role="alert" className="notice error">{error}</p>}
    {notice && <p role="status" aria-live="polite" className="notice"><span>{notice}</span></p>}
    {!result && <p className="muted small">交卷后打开本道错题，可确认技能、补充依据并选择专项练习。</p>}
    {result && system && <>
      <div className="note-box" aria-label="技能确认" id="agent-skill-confirmation">
        <p><b>{result.confirmed_skill ? '已确认技能' : '系统建议'}：</b>
          {result.confirmed_skill
            ? <span>{skills[result.confirmed_skill]}</span>
            : system.candidate_only
              ? <span>暂不判定（规则未命中，下面是模型候选）</span>
              : <span>{system.label}</span>}
        </p>
        {result.confirmed_skill && <p className="muted small">
          系统建议：{system.candidate_only ? '暂不判定（模型候选）' : system.label}。
        </p>}
        <p className="muted small">
          {system.explanation || '请结合原文判断。'}
          {system.reasons.length > 0 && ` ${system.reasons.join('；')}。`}
        </p>
        {system.candidate_only && <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, margin: '8px 0' }}>
          {system.candidates.map(candidate => <button
            key={candidate.skill}
            type="button"
            className={result.confirmed_skill === candidate.skill ? 'primary sm' : 'ghost sm'}
            disabled={busy}
            onClick={() => void submit('skill', { mode: 'choose', skill: candidate.skill })}
          >选择{skills[candidate.skill]}</button>)}
          <button type="button" className="ghost sm" disabled={busy} onClick={openSkillEditor}>其他技能</button>
          <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('skill', { mode: 'defer' })}>暂时无法判断</button>
          <span className="muted small">模型参考得分：
            {system.candidates.map(candidate => `${skills[candidate.skill]} ${candidate.model_reference_score.toFixed(2)}`).join('，')}
            。得分未经概率校准。</span>
        </div>}
        {!result.confirmed_skill && !system.candidate_only && result.user_skill_mode !== 'defer' && <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, margin: '8px 0' }}>
          <button type="button" className="primary sm" disabled={busy}
            onClick={() => void submit('skill', { mode: 'adopt', skill: system.skill })}>采用该建议</button>
          <button type="button" className="ghost sm" disabled={busy} onClick={openSkillEditor}>修改技能</button>
          <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('skill', { mode: 'defer' })}>暂时无法判断</button>
        </div>}
        {result.confirmed_skill && <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, margin: '8px 0' }}>
          <span className="tag info">当前训练目标：{skills[result.confirmed_skill]}</span>
          <button type="button" className="ghost sm" disabled={busy} onClick={openSkillEditor}>修改技能</button>
          <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('skill', { mode: 'defer' })}>改为暂时无法判断</button>
        </div>}
        {!result.confirmed_skill && !system.candidate_only && result.user_skill_mode === 'defer' && <p className="muted small">
          你已选择“暂时无法判断”；推荐练习暂缓，仍可继续回看原文。
          <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('skill', { mode: 'adopt', skill: system.skill })}>采用系统建议</button>
          <button type="button" className="ghost sm" disabled={busy} onClick={openSkillEditor}>现在确认技能</button>
        </p>}
        {skillEditor && <div style={{ marginTop: 8 }}>
          <div role="group" aria-label="选择考查技能">
            {skillKeys.map(key => <button
              key={key}
              type="button"
              className={skillDraft === key ? 'primary sm' : 'ghost sm'}
              aria-pressed={skillDraft === key}
              disabled={busy}
              onClick={() => setSkillDraft(key)}
              title={skillHelp[key]}
            >{skills[key]}</button>)}
          </div>
          <p className="muted small" style={{ margin: '6px 0' }}>{skillDraft ? skillHelp[skillDraft] : '选择后可用一句话补充理由。'}</p>
          <label className="muted small" style={{ display: 'block' }}>补充理由（可选）
            <input value={skillNote} disabled={busy} maxLength={1000} onChange={event => setSkillNote(event.target.value)}
              placeholder="例如：题干问的是作者态度，需要推断" style={{ width: '100%', marginTop: 4 }} />
          </label>
          <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
            <button type="button" className="primary sm" disabled={busy || !skillDraft}
              onClick={() => void submit('skill', { mode: 'choose', skill: skillDraft, note: skillNote || null })}>保存技能选择</button>
            <button type="button" className="ghost sm" disabled={busy} onClick={() => setSkillEditor(false)}>取消</button>
          </div>
        </div>}
        {result.needs_confirmation && !result.confirmed_skill && <p className="muted small">当前配置仍要求逐题确认技能；确认后才会生成推荐。</p>}
      </div>

      <div className="note-box" aria-label="做题错因与系统异议">
        <p><b>我的做题错因</b> <span className="muted small">（只记录我为什么做错，不代表系统判断有误）</span></p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {mistakeReasons.map(item => <button
            key={item}
            type="button"
            className={reasonDraft === item ? 'primary sm' : 'ghost sm'}
            aria-pressed={reasonDraft === item}
            disabled={busy}
            onClick={() => setReasonDraft(item)}
          >{item}</button>)}
          <button type="button" className={reasonDraft === '' ? 'primary sm' : 'ghost sm'}
            aria-pressed={reasonDraft === ''} disabled={busy} onClick={() => setReasonDraft('')}>暂不记录</button>
        </div>
        {legacyReasons.has(savedReason) && <p className="muted small">旧记录“定位错误”已拆分：请改为具体做题错因，或仅对系统提出异议。</p>}
        <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
          <button type="button" className="ghost sm" disabled={busy || !reasonDirty}
            onClick={() => void submit('reason', { reason: reasonDraft || null })}>保存做题错因</button>
          {savedReason && <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('reason', { reason: null })}>清除记录</button>}
        </div>
        <p className="muted small" style={{ marginTop: 12 }}><b>对系统分析有异议？</b> 与做题错因分开记录。</p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          <button type="button" className="ghost sm" disabled={busy} onClick={openSkillEditor}>技能判断不符</button>
          <button type="button" className="ghost sm" disabled={busy} onClick={openEvidenceEditor}>依据段落不准确</button>
          <button type="button" className="ghost sm" disabled={busy} onClick={focusRecommendation}>推荐练习不合适</button>
        </div>
        <p className="muted small">选择后在对应区域提交；系统异议不会自动计入你的做题错因。</p>
      </div>

      {result.operation_hint && <p className="muted small">训练动作线索：{result.operation_hint.label}
        {result.operation_hint.scope === 'paragraph' ? '（指定段落）' : result.operation_hint.scope === 'global' ? '（全文）' : ''}。
        这是根据题干与技能得到的候选，尚未独立人工核验。</p>}
      {result.learning_guidance && <p>{result.learning_guidance}</p>}

      <h4 id="agent-evidence">相关原文</h4>
      {result.evidence.note && <p className="muted small">{result.evidence.note}</p>}
      {result.evidence.status === 'global' && <p className="muted">系统判断：这道题涉及文章整体，可回到左侧通读。</p>}
      {result.evidence.status === 'unavailable' && <p className="muted">系统暂未定位到可靠的候选段落。</p>}
      {result.evidence.paragraphs.map(paragraph => <div key={paragraph.paragraph_id}>
        <button type="button" className="ghost sm" onClick={() => jumpToParagraph(paragraph.paragraph_id)}>
          定位到第 {paragraphNumber(paragraph.paragraph_id) ?? '?'} 段
        </button>
        <p lang="en">{paragraph.text}</p>
      </div>)}
      {result.user_evidence && <div className="note-box" aria-label="你补充的依据">
        <p><b>你补充的依据：</b>{evidenceLabel(result.user_evidence)}</p>
        {result.user_evidence.note && <p className="muted small">补充理由：{result.user_evidence.note}</p>}
        {result.user_evidence.scope === 'paragraphs' && <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {result.user_evidence.paragraph_ids.map(paragraphId => <button key={paragraphId} type="button"
            className="ghost sm" onClick={() => jumpToParagraph(paragraphId)}>定位到第 {paragraphNumber(paragraphId) ?? '?'} 段</button>)}
        </div>}
        <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
          <button type="button" className="ghost sm" disabled={busy} onClick={openEvidenceEditor}>修改依据</button>
          {evidenceChange && <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('withdraw', { event_id: evidenceChange.event_id })}>撤回依据补充</button>}
        </div>
        <p className="muted small">系统候选仍然保留在上方；依据纠正不会自动修改技能判断。</p>
      </div>}
      {!evidenceEditor && <p style={{ marginTop: 6 }}>
        <button type="button" className="ghost sm" disabled={busy} onClick={openEvidenceEditor}>
          依据不准确？选择我认为的依据
        </button>
      </p>}
      {evidenceEditor && <div className="note-box" aria-label="选择依据段落">
        <p className="muted small">系统候选：{result.evidence.paragraphs.length
          ? `第 ${paragraphLabel(result.evidence.paragraphs.map(item => item.paragraph_id))} 段`
          : result.evidence.status === 'global' ? '需要结合全文（系统判断）' : '暂未定位'}</p>
        <div role="group" aria-label="依据类型">
          {([['paragraphs', '选择段落'], ['global', '需要结合全文'], ['not_found', '暂时找不到依据']] as const).map(([value, label]) =>
            <button key={value} type="button" className={evidenceScope === value ? 'primary sm' : 'ghost sm'}
              aria-pressed={evidenceScope === value} disabled={busy} onClick={() => setEvidenceScope(value)}>{label}</button>)}
        </div>
        {evidenceScope === 'paragraphs' && <div style={{ maxHeight: 280, overflowY: 'auto', border: '1px solid var(--border)', borderRadius: 8, padding: 8, marginTop: 8 }}>
          {articleParagraphs.map(paragraph => {
            const checked = evidencePick.includes(paragraph.paragraph_id)
            return <div key={paragraph.paragraph_id} style={{ display: 'flex', alignItems: 'flex-start', gap: 6, padding: '4px 0' }}>
              <input type="checkbox" checked={checked} disabled={busy}
                aria-label={`第 ${paragraphNumber(paragraph.paragraph_id)} 段`}
                onChange={() => setEvidencePick(current => checked
                  ? current.filter(item => item !== paragraph.paragraph_id)
                  : [...current, paragraph.paragraph_id])} />
              <div style={{ flex: 1 }}>
                <button type="button" className="ghost sm" style={{ padding: 0, minHeight: 0 }}
                  onClick={() => jumpToParagraph(paragraph.paragraph_id)}>第 {paragraphNumber(paragraph.paragraph_id)} 段</button>
                <span className="muted small" style={{ display: 'block' }}>{preview(paragraph.text)}</span>
              </div>
            </div>
          })}
          {!articleParagraphs.length && <p className="muted small">文章段落暂不可用，请刷新分析。</p>}
        </div>}
        <label className="muted small" style={{ display: 'block', marginTop: 8 }}>补充理由（可选）
          <input value={evidenceNote} disabled={busy} maxLength={1000} onChange={event => setEvidenceNote(event.target.value)}
            placeholder="例如：最后一句才给出研究结论" style={{ width: '100%', marginTop: 4 }} />
        </label>
        <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
          <button type="button" className="primary sm" disabled={busy || (evidenceScope === 'paragraphs' && !evidencePick.length)}
            onClick={submitEvidence}>保存依据</button>
          <button type="button" className="ghost sm" disabled={busy} onClick={() => setEvidenceEditor(false)}>取消</button>
        </div>
      </div>}

      {(skillChange || reasonChange || evidenceChange || exclusions.length > 0 || result.confirmed_skill || result.user_skill_mode) && <div className="note-box" aria-label="本次修改">
        <p><b>本次修改</b></p>
        <p>系统建议：{system.candidate_only ? '暂不判定（模型候选）' : system.label}</p>
        {result.confirmed_skill && <p>用户选择：{skills[result.confirmed_skill]}（{skillModeLabel(result.user_skill_mode)}）{result.user_skill_note ? ` · ${result.user_skill_note}` : ''}</p>}
        {result.user_skill_mode === 'defer' && !result.confirmed_skill && <p>用户选择：暂时无法判断</p>}
        {result.reason && <p>做题错因：{result.reason}</p>}
        {result.user_evidence && <p>用户补充依据：{evidenceLabel(result.user_evidence)}{result.user_evidence.note ? ` · ${result.user_evidence.note}` : ''}</p>}
        {exclusions.length > 0 && <p>已排除推荐：{exclusions.map(item => item.question_id).join('、')}</p>}
        {result.recommendation_updated && (result.user_skill_mode === 'defer'
          ? <p className="muted small">本次推荐已暂缓。</p>
          : <p className="muted small">本次推荐已更新。</p>)}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {skillChange && <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('withdraw', { event_id: skillChange.event_id })}>撤回技能修改</button>}
          {reasonChange && <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('withdraw', { event_id: reasonChange.event_id })}>撤回做题错因</button>}
          {evidenceChange && <button type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('withdraw', { event_id: evidenceChange.event_id })}>撤回依据补充</button>}
          {exclusions.map(item => <button key={item.feedback_event_id} type="button" className="ghost sm" disabled={busy}
            onClick={() => void submit('withdraw', { event_id: item.feedback_event_id })}>撤回推荐排除</button>)}
        </div>
      </div>}

      <details><summary>查看模型与评估状态</summary><p className="muted small">
        模型 {result.model_info.version} · {result.model_info.training_questions} 道
        {result.model_info.training_kind === 'authored_demo' ? '自编题'
          : (result.model_info.training_exams?.length || 1) > 1 ? '跨考试英语真题' : '四级真题'}训练样本
        {result.model_info.annotation_provenance.startsWith('ai_') && ' · AI 辅助标注'}
      </p>
        {result.model_info.release && <p className="muted small">版本：{result.model_info.release.id}。人工评估：
          {result.model_info.release.independent_human_evaluation === 'development_review_completed_and_single_article_smoke_only'
            ? '已完成开发复评及单篇五题冒烟；尚不能证明总体泛化或学习提分'
            : result.model_info.release.independent_human_evaluation === 'pending' ? '待完成' : '未作声明'}。</p>}
      </details>

      <h4 id="agent-recommendations">专项练习</h4>
      {notice && (notice.includes('已移除该推荐') || notice.includes('推荐排除') || notice.includes('候选不足'))
        && <p role="status" aria-live="polite" className="notice"><span>{notice}</span></p>}
      {result.history_warnings?.map(warning => <p className="muted small" key={warning}>{warning}</p>)}
      {result.recommendation_meta?.note && <p className="muted small">{result.recommendation_meta.note}</p>}
      {!result.recommendations.length && <p className="muted">
        {result.requires_confirmation ? '确认技能后显示练习。' : '目前没有符合条件的未做练习。'}
      </p>}
      {result.confirmed_skill && <p>本次训练目标：{skills[result.confirmed_skill]}</p>}
      {result.recommendations.map(item => <div key={item.question_id} className="note-box" style={highlight === item.question_id
        ? { border: '1px solid var(--primary)', borderRadius: 8, padding: 8 } : undefined}>
        <p lang="en">{item.stem}</p>
        <p className="muted small">{item.title} · {item.supplementary ? '补充练习' : '专项练习'} · 预测技能：{skills[item.skill]}
          {highlight === item.question_id && <span className="tag info" style={{ marginLeft: 6 }}>新补充</span>}
        </p>
        {item.reason && <p className="muted small">{item.reason}</p>}
        {item.operation_hint && <p className="muted small">动作线索：{item.operation_hint.label}。
          {item.operation_match ? '与本次动作线索一致，仍需核对。' : '动作匹配尚不确定。'}</p>}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          <button type="button" className="primary sm" disabled={busy} onClick={() => void practice(item.question_id)}>开始专项练习</button>
          <button type="button" className="ghost sm" disabled={busy}
            onClick={() => setRecDraft({ questionId: item.question_id, reason: '', skill: '', focus: '', note: '' })}>
            这道推荐不合适
          </button>
        </div>
        {recDraft?.questionId === item.question_id && <div className="note-box" aria-label="推荐反馈">
          <p className="muted small">请选择具体理由；提交后本轮会排除这道题并尝试补充候选。</p>
          {(['skill_mismatch', 'focus_mismatch', 'already_done'] as RecReason[]).map(value =>
            <label key={value} style={{ display: 'flex', alignItems: 'center', gap: 6, margin: '4px 0' }}>
              <input type="radio" name={`rec-${item.question_id}`} checked={recDraft.reason === value} disabled={busy}
                onChange={() => setRecDraft({ ...recDraft, reason: value })} />
              {recommendationReasonLabels[value]}
            </label>)}
          {recDraft.reason === 'skill_mismatch' && <label className="muted small" style={{ display: 'block' }}>你认为实际考查的技能
            <select value={recDraft.skill} disabled={busy}
              onChange={event => setRecDraft({ ...recDraft, skill: event.target.value as Skill | '' })}
              style={{ display: 'block', width: '100%', marginTop: 4 }}>
              <option value="">请选择</option>
              {skillKeys.map(key => <option key={key} value={key}>{skills[key]}</option>)}
            </select>
          </label>}
          {recDraft.reason === 'focus_mismatch' && <label className="muted small" style={{ display: 'block' }}>你认为需要的练习重点
            <select value={recDraft.focus} disabled={busy}
              onChange={event => setRecDraft({ ...recDraft, focus: event.target.value })}
              style={{ display: 'block', width: '100%', marginTop: 4 }}>
              <option value="">请选择或在下栏补充</option>
              {focusOptions.map(value => <option key={value} value={value}>{value}</option>)}
            </select>
          </label>}
          <label className="muted small" style={{ display: 'block', marginTop: 6 }}>补充说明（可选）
            <input value={recDraft.note} disabled={busy} maxLength={1000}
              onChange={event => setRecDraft({ ...recDraft, note: event.target.value })}
              placeholder="例如：这道题需要查事实，不需要推断原因" style={{ width: '100%', marginTop: 4 }} />
          </label>
          <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
            <button type="button" className="primary sm" disabled={busy || !recDraft.reason
              || (recDraft.reason === 'skill_mismatch' && !recDraft.skill)
              || (recDraft.reason === 'focus_mismatch' && !recDraft.focus && !recDraft.note)}
              onClick={() => submitRecommendation(recDraft)}>提交反馈</button>
            <button type="button" className="ghost sm" disabled={busy} onClick={() => setRecDraft(null)}>取消</button>
          </div>
        </div>}
      </div>)}
      <p className="muted small">本次分析已保存，可在交卷结果下查看专项训练记录与修改记录。做题错因、系统异议和推荐反馈分别记录。</p>
    </>}
  </section>
}

type FeedbackEvent = {
  event_id: string
  kind: string
  field: string
  objection_type: string | null
  value: any
  reason: string | null
  display: any
  status: string
  recommendation_updated?: boolean
  created_at: string
}

type TrainingHistory = {
  runs: { run_id: string; uid: string; model_version: string; confirmed_skill: Skill | null; self_report_reason: string | null; run_kind?: string }[]
  practice_links: { link_id: string; session_id: number; uid: string; target_skill: Skill; candidate_skill: Skill; verdict: string | null; assisted: number }[]
  recent_by_predicted_skill: Partial<Record<Skill, { independent_correct: number; independent_wrong: number; assisted: number; ungraded: number }>>
  feedback_events?: FeedbackEvent[]
  counts?: { analysis_views: number; feedback_events: number; withdrawn_events: number }
  counts_basis?: string
  note: string
}

function historyEventText(event: FeedbackEvent) {
  if (event.kind === 'skill') {
    const systemSkill = event.display?.system_suggestion?.skill as Skill | undefined
    if (event.value?.mode === 'defer') return `技能：暂时无法判断（系统建议：${systemSkill ? skills[systemSkill] : '未判定'}）`
    if (event.value?.mode === 'adopt') return `技能：采用系统建议「${event.value?.skill ? skills[event.value.skill as Skill] : '未确认'}」`
    return `技能：${systemSkill ? skills[systemSkill] : '未判定'} → ${event.value?.skill ? skills[event.value.skill as Skill] : '未确认'}`
  }
  if (event.kind === 'reason') return `做题错因：${event.value?.reason || '已清除'}`
  if (event.kind === 'evidence') {
    const scope = event.value?.scope
    if (scope === 'global') return '依据补充：需要结合全文'
    if (scope === 'not_found') return '依据补充：暂时找不到依据'
    return `依据补充：第 ${paragraphLabel(event.value?.paragraph_ids || [])} 段${event.value?.note ? ` · ${event.value.note}` : ''}`
  }
  if (event.kind === 'recommendation') {
    return `推荐反馈：${recommendationReasonLabels[event.value?.reason] || event.value?.reason || ''}`
      + (event.value?.displayed_stem ? ` · ${preview(event.value.displayed_stem, 40)}` : '')
      + (event.value?.suggested_skill ? ` · 你认为：${skills[event.value.suggested_skill as Skill]}` : '')
  }
  if (event.kind === 'withdraw') {
    const kind = event.value?.withdrawn_kind
    return `撤回：${eventLabels[kind] || kind || '修改'}`
  }
  return event.kind
}

export function AgentHistory({ sessionId }: { sessionId: number }) {
  const [history, setHistory] = useState<TrainingHistory>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const navigate = useNavigate()
  const sequence = useRef(0)
  async function refresh() {
    const request = ++sequence.current
    setBusy(true)
    setError('')
    try {
      const data = await api<TrainingHistory>(`/api/reading-agent/history?session_id=${sessionId}`)
      if (request === sequence.current) setHistory(data)
    } catch (cause) {
      if (request === sequence.current) setError(cause instanceof Error ? cause.message : '无法读取训练记录')
    } finally {
      if (request === sequence.current) setBusy(false)
    }
  }
  useEffect(() => { setHistory(undefined); void refresh(); return () => { sequence.current++ } }, [sessionId])
  const verdicts: Record<string, string> = { correct: '答对', wrong: '答错', unanswered: '未答', no_key: '无答案未判分', unavailable: '暂无可用判分' }
  const events = history?.feedback_events || []
  return <section className="card" aria-label="专项训练记录" style={{ padding: '1rem', marginTop: '1rem' }}>
    <h3>专项训练记录</h3>
    <button type="button" className="ghost sm" disabled={busy} onClick={() => void refresh()}>{busy ? '更新中…' : '刷新训练记录'}</button>
    {error && <p role="alert">{error}</p>}
    {history && <>
      {!history.runs.length && !history.practice_links.length && <p className="muted">分析一道阅读错题后，可从推荐练习开始专项训练。</p>}
      {history.counts && <p className="muted small">
        分析查看 {history.counts.analysis_views} 次 · 提交反馈 {history.counts.feedback_events} 次 · 已撤回 {history.counts.withdrawn_events} 次
        {history.counts_basis ? `（${history.counts_basis}）` : ''}
      </p>}
      {history.practice_links.map(link => <p key={link.link_id}>
        <button type="button" className="ghost sm" onClick={() => navigate(`/practice/${link.session_id}`)}>打开专项练习</button>
        {' '}目标：{skills[link.target_skill]} · {link.verdict ? verdicts[link.verdict] : '尚未交卷'}{link.assisted ? '（查看过答案，单列统计）' : ''}
      </p>)}
      {Object.entries(history.recent_by_predicted_skill).map(([skillName, stats]) => <p key={skillName}>
        {skills[skillName as Skill]}：独立答对 {stats.independent_correct}，独立答错 {stats.independent_wrong}，查看答案后作答 {stats.assisted}，未判分 {stats.ungraded}
      </p>)}
      {events.length > 0 && <details open={events.length <= 3}><summary>查看修改记录（{events.length}）</summary>
        {events.map(event => <div key={event.event_id} style={{ padding: '6px 0', borderBottom: '1px solid var(--border)' }}>
          <p style={{ margin: 0 }}>
            <span className="muted small">{new Date(event.created_at).toLocaleString('zh-CN')} · {event.kind === 'withdraw' ? '撤回' : eventLabels[event.kind] || event.kind} · {event.field}</span>
            {event.status === 'withdrawn' && <span className="tag warn" style={{ marginLeft: 6 }}>已撤回</span>}
            {event.recommendation_updated && <span className="tag info" style={{ marginLeft: 6 }}>已更新推荐</span>}
          </p>
          <p style={{ margin: '2px 0' }}>{historyEventText(event)}</p>
          {event.display?.evidence?.paragraph_ids?.length > 0 && <p className="muted small" style={{ margin: 0 }}>
            当时系统候选：第 {paragraphLabel(event.display.evidence.paragraph_ids)} 段
          </p>}
          {event.display?.system_suggestion?.candidate_only && <p className="muted small" style={{ margin: 0 }}>当时系统只展示模型候选。</p>}
        </div>)}
      </details>}
      {history.runs.length > 0 && <details><summary>查看分析与确认记录</summary>{history.runs.map(run => <p key={run.run_id}>
        {run.uid} · {run.model_version} · {run.confirmed_skill ? `确认：${skills[run.confirmed_skill]}` : '未手动确认'}
        {run.self_report_reason ? ` · 自报错因：${run.self_report_reason}` : ''}
        {run.run_kind === 'view' ? ' · 查看' : ''}
      </p>)}</details>}
      <p className="muted small">{history.note}</p>
    </>}
  </section>
}
