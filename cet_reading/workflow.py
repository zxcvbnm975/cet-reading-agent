"""Transparent confirmation, paragraph retrieval and cross-article ranking."""
import math
import re

from sklearn.metrics.pairwise import cosine_similarity

from .data import DataError, SKILLS, model_text
from .operations import compatible, evidence_scope, operation_hint
from .holdout import paper


def validate_config(config):
    if config is None:
        return None
    required = {'version', 'confirmation', 'retrieval', 'recommendation'}
    if not required <= config.keys():
        raise DataError('Incomplete workflow configuration')
    c, e, r = config['confirmation'], config['retrieval'], config['recommendation']
    if e['method'] not in ('word_overlap', 'tfidf') or e['query_mode'] not in ('stem', 'stem_options', 'weighted'):
        raise DataError('Unknown evidence method')
    if r['method'] not in ('similarity', 'legacy_hard', 'soft', 'ablation', 'action_soft'):
        raise DataError('Unknown recommendation method')
    if r['method'] == 'ablation' and r.get('skill_signal') not in ('similarity', 'rules', 'model', 'combined'):
        raise DataError('Unknown recommendation skill signal')
    for value in (c['minimum_score'], c['minimum_gap'], r['skill_weight'], r['minimum_similarity'], r['minimum_score']):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise DataError('Invalid workflow score threshold')
    for value in (e.get('option_weight', .25), r.get('operation_weight', .25)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise DataError('Invalid operation or option weight')
    for value in (e.get('scope_aware', False), r.get('exclude_same_paper', False), r.get('use_model_signal', True),
                  c.get('always_confirm', False), c.get('abstain_on_rule_miss', False)):
        if type(value) is not bool:
            raise DataError('Workflow switches must be booleans')
    return config


def confidence(prediction, ranking, config):
    """Scores are uncalibrated LR references, including when a rule chose the class."""
    top, second = ranking[:2]
    agreement = prediction['predicted_skill'] == top[0]
    accepted = agreement and top[1] >= config['minimum_score'] and top[1] - second[1] >= config['minimum_gap']
    reasons = []
    if not agreement:
        reasons.append('规则与模型建议不一致')
    if top[1] < config['minimum_score']:
        reasons.append('模型参考得分不足')
    if top[1] - second[1] < config['minimum_gap']:
        reasons.append('模型前两类得分接近')
    if config.get('always_confirm'):
        accepted = False
        reasons.append('当前验证证据不足，暂需确认')
    return accepted, reasons


def reference_paragraph(stem, count):
    last = re.search(r'\b(?:last|final)\s+paragraph\b|最后一段|末段', stem, re.I)
    first = re.search(r'\bfirst\s+paragraph\b|第一段|首段', stem, re.I)
    number = re.search(r'\bpara(?:graph)?s?\.?\s*(\d+)\b', stem, re.I)
    ordinal = re.search(r'\b(\d+)(?:st|nd|rd|th)\s+paragraph\b', stem, re.I)
    raw = count if last else 1 if first else int((number or ordinal)[1]) if number or ordinal else None
    has_line = bool(re.search(r'\blines?\s*\d+', stem, re.I))
    return {
        'index': raw - 1 if raw is not None and 1 <= raw <= count else None,
        'invalid_paragraph_reference': raw is not None and not 1 <= raw <= count,
        'line_reference_status': 'paragraph_only' if has_line and raw is not None else 'not_mapped' if has_line else 'absent',
    }


def retrieve(study, question_id, skill, config):
    q = study.questions[question_id]
    paragraphs = study.passages[q['passage_id']]['paragraphs']
    reference = reference_paragraph(q['stem'], len(paragraphs))
    scope_aware = config.get('scope_aware', False)
    paragraph_idea = scope_aware and skill == 'main_idea' and evidence_scope(q['stem'], skill) == 'paragraph'
    if skill == 'main_idea' and not paragraph_idea:
        return {'status': 'global', 'paragraphs': [], 'method': 'global', 'note': '主旨题请通读全文。'}
    if paragraph_idea and reference['index'] is None:
        return {'status': 'unavailable', 'paragraphs': [], 'method': 'scope_uncertain',
                'scope': 'paragraph', 'note': '这是段落主旨题，但段号缺失或越界，请先核对题干。', **reference}
    note = ('题干有行号，但缺少可靠行号映射；仅展示段落候选。'
            if reference['line_reference_status'] != 'absent' else '')
    if config['use_references'] and reference['index'] is not None:
        return {'status': 'candidates', 'paragraphs': [paragraphs[reference['index']]],
                'method': 'stem_reference', 'note': note, **reference}
    query = model_text(q, config['query_mode'] == 'stem_options')
    if config['method'] == 'word_overlap':
        analyzer = study.retriever.build_analyzer()
        terms = set(analyzer(query))
        scores = [len(terms & set(analyzer(p['text']))) for p in paragraphs]
    else:
        scores = cosine_similarity(study.retriever.transform([query]),
                                   study.retriever.transform([p['text'] for p in paragraphs]))[0]
    if config['query_mode'] == 'weighted':
        weight = config.get('option_weight', .25)
        queries = [q['stem'], ' '.join(q['options'][letter] for letter in 'ABCD')]
        if config['method'] == 'word_overlap':
            analyzer = study.retriever.build_analyzer()
            terms = [set(analyzer(text)) for text in queries]
            values = [[len(tokens & set(analyzer(p['text']))) for p in paragraphs] for tokens in terms]
        else:
            values = cosine_similarity(study.retriever.transform(queries),
                                       study.retriever.transform([p['text'] for p in paragraphs]))
        scores = [(1 - weight) * a + weight * b for a, b in zip(*values)]
    ranked = sorted(enumerate(scores), key=lambda row: (-row[1], row[0]))
    candidates = [paragraphs[i] for i, value in ranked[:2] if value > 0]
    return {'status': 'candidates' if candidates else 'unavailable', 'paragraphs': candidates,
            'method': config['method'], 'note': note, **reference}


def recommendations(study, question_id, target_skill, seen, config, excluded=None):
    q = study.questions[question_id]
    origin = study.passages[q['passage_id']]
    row = study.indices[question_id]
    excluded = set(excluded or ())
    ranked = []
    counts = {'seen': 0, 'user_rejected': 0, 'same_article_or_group': 0, 'invalid': 0, 'low_relevance': 0}
    for candidate in study.questions.values():
        key = candidate['question_id']
        passage = study.passages[candidate['passage_id']]
        if key in seen:
            counts['seen'] += 1
            continue
        if key in excluded:
            counts['user_rejected'] += 1
            continue
        same_paper = config.get('exclude_same_paper', False) and paper(candidate['passage_id']) == paper(q['passage_id'])
        if (same_paper or candidate['passage_id'] == q['passage_id'] or passage['duplicate_group_id'] == origin['duplicate_group_id']
                or passage.get('normalized_body_sha256') and passage.get('normalized_body_sha256') == origin.get('normalized_body_sha256')):
            counts['same_article_or_group'] += 1
            continue
        if candidate['status'] != 'reviewed' or candidate['reference_answer'] not in candidate['options']:
            counts['invalid'] += 1
            continue
        idx = study.indices[key]
        predicted = study.decisions[idx]['predicted_skill']
        similarity = float(study.question_vectors[row].multiply(study.question_vectors[idx]).sum())
        model_score = float(study.scores[idx][study.classes.index(target_skill)])
        match = predicted == target_skill
        if config['method'] == 'legacy_hard':
            if not match:
                continue
            score = .7 * model_score + .3 * similarity
        elif config['method'] == 'ablation':
            from .baseline import predict_skill

            rule_match = predict_skill(candidate['stem']) == target_skill
            signal = config['skill_signal']
            if similarity <= 0 or (not rule_match and similarity < config['minimum_similarity']):
                counts['low_relevance'] += 1
                continue
            if signal == 'similarity':
                score = similarity
            else:
                compatibility = {'rules': float(rule_match), 'model': model_score,
                                 'combined': .5 * float(rule_match) + .5 * model_score}[signal]
                score = config['skill_weight'] * compatibility + (1 - config['skill_weight']) * similarity
        elif config['method'] == 'similarity':
            score = similarity
        else:
            # A ranking compatibility score, explicitly not a probability.
            skill_score = .5 * float(match) + .5 * model_score if config.get('use_model_signal', True) else float(match)
            weight = config['skill_weight']
            score = weight * skill_score + (1 - weight) * similarity
            if (not match and similarity < config['minimum_similarity']) or score < config['minimum_score']:
                counts['low_relevance'] += 1
                continue
            if config['method'] == 'action_soft':
                target = operation_hint(q['stem'], target_skill)
                action = operation_hint(candidate['stem'], predicted)
                weight = config.get('operation_weight', .25)
                score = (1 - weight) * score + weight * float(match and compatible(target, action))
        ranked.append((score, key, predicted, similarity, model_score))
    results, used = [], set()
    for score, key, predicted, similarity, model_score in sorted(ranked, key=lambda r: (-r[0], r[1])):
        candidate = study.questions[key]
        passage = study.passages[candidate['passage_id']]
        group = passage['duplicate_group_id']
        if group in used:
            continue
        results.append({
            'question_id': key, 'title': passage['title'], 'stem': candidate['stem'],
            'skill': predicted, 'predicted_skill': predicted, 'target_skill': target_skill,
            'supplementary': predicted != target_skill,
            'reason': '预测技能与训练目标一致' if predicted == target_skill else '题面相关的补充练习，预测技能与目标不同',
            'ranking_score': score, 'model_reference_score': model_score, 'text_similarity': similarity,
            **({'operation_hint': operation_hint(candidate['stem'], predicted),
                'target_operation_hint': operation_hint(q['stem'], target_skill),
                'operation_match': compatible(operation_hint(q['stem'], target_skill),
                                              operation_hint(candidate['stem'], predicted))}
               if config['method'] == 'action_soft' else {}),
        })
        used.add(group)
        if len(results) == 3:
            break
    return results, {
        'method': config['method'], 'filter_counts': counts, 'returned': len(results),
        'note': '候选不足或相关性不足，保留少于三道练习。' if len(results) < 3 else '',
        'relevance_basis': '预测技能与文本相关性，未保证学习效果',
    }
