"""Reading analysis and cross-passage practice recommendations."""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import DataError, SKILLS, model_rows, model_text, validate
from .experiments import feature_rows, fit_classifier, text_vectorizer
from .classification import decision, policy
from . import workflow
from .feedback import LEGACY_REASONS, MISTAKE_REASONS
from .holdout import body, sha
from .operations import operation_hint
from .baseline import RULES

SKILL_NAMES = dict(zip(SKILLS, ("细节理解", "推理判断", "主旨概括", "词义理解")))
REASONS = MISTAKE_REASONS


class Study:
    def __init__(self, dataset: dict, catalog=None, bundle=None, classifier_config=None, workflow_config=None):
        self.summary = validate(dataset)
        passages, questions = catalog if catalog is not None else (dataset["passages"], dataset["questions"])
        self.passages = {item["passage_id"]: {**item, 'normalized_body_sha256': sha(body(item))} for item in passages}
        self.questions = {item["question_id"]: item for item in questions}
        if not self.questions:
            raise DataError("The active database has no usable CET-4 reading questions.")

        self.classifier_config = policy(bundle.get('classifier_config') if bundle is not None else classifier_config)
        self.workflow_config = workflow.validate_config(bundle.get('workflow_config') if bundle is not None else workflow_config)
        self.model = bundle["classifier"] if bundle is not None else fit_classifier(
            feature_rows(dataset, 'train', self.classifier_config['feature_mode']), c=self.classifier_config['c'])
        self.question_ids = list(self.questions)
        texts = [model_text(self.questions[key]) for key in self.question_ids]
        self.indices = {key: i for i, key in enumerate(self.question_ids)}
        # Classification features can change without changing recommendation features.
        self.recommendation_vectorizer = bundle.get('recommendation_vectorizer') if bundle is not None else None
        if self.recommendation_vectorizer is None:
            self.recommendation_vectorizer = text_vectorizer().fit([row['text'] for row in model_rows(dataset, 'train')])
        self.question_vectors = self.recommendation_vectorizer.transform(texts)
        classifier_texts = [model_text(self.questions[key], self.classifier_config['feature_mode'] == 'stem_options')
                            for key in self.question_ids]
        self.scores = self.model.predict_proba(classifier_texts)
        model_predictions = self.model.predict(classifier_texts)
        self.decisions = [decision(self.questions[key]['stem'], prediction, self.classifier_config['strategy'])
                          for key, prediction in zip(self.question_ids, model_predictions)]
        self.classes = self.model.classes_.tolist()

        # Remove common question boilerplate without discarding the actual query words.
        boilerplate = "what which when where why how can does most about inferred infer passage paragraph closest meaning".split()
        if bundle is not None:
            self.retriever = bundle["retriever"]
        else:
            self.retriever = TfidfVectorizer(stop_words=boilerplate, sublinear_tf=True)
            self.retriever.fit([
                paragraph["text"] for passage in dataset["passages"]
                if passage["split"] == "train" for paragraph in passage["paragraphs"]
            ])

    def classification(self, question_id):
        scores = self.scores[self.indices[question_id]]
        ranking = sorted(zip(self.classes, map(float, scores)), key=lambda x: (-x[1], x[0]))
        best, second = ranking[:2]
        result = self.decisions[self.indices[question_id]]
        rule_based = result['prediction_source'] != 'logistic'
        needs_confirmation = rule_based or best[1] < .60 or best[1] - second[1] < .15
        reasons = ['当前预测需要确认'] if needs_confirmation else []
        if self.workflow_config:
            accepted, reasons = workflow.confidence(result, ranking, self.workflow_config['confirmation'])
            needs_confirmation = not accepted
            if (self.workflow_config['confirmation'].get('abstain_on_rule_miss')
                    and self.classifier_config['strategy'] == 'rules'
                    and not any(re.search(pattern, self.questions[question_id]['stem'], re.I) for _, pattern in RULES)):
                result = {**result, 'prediction_source': 'rule_abstention',
                          'baseline_predicted_skill': result['predicted_skill'], 'suggested_skill': best[0],
                          'judgment_status': 'provisional_needs_confirmation', 'rule_status': 'unmatched'}
        if result.get('judgment_status') == 'provisional_needs_confirmation':
            needs_confirmation = True
            reasons = list(dict.fromkeys([*reasons, '题干未命中明确规则，当前为模型候选，请自行确认']))
        suggested = result.get('suggested_skill', result['predicted_skill'])
        suggestions = [suggested] + [skill for skill, _ in ranking if skill != suggested]
        return {
            **result,
            "needs_confirmation": needs_confirmation,
            "confirmation_reasons": reasons,
            "confirmation_candidates": [
                {'skill': skill, 'model_reference_score': dict(ranking)[skill],
                 'explanation': ('当前分类方案的建议' if i == 0 else '模型给出的另一种可能；可自行修改')}
                for i, skill in enumerate(suggestions[:2])],
            "model_top_two": [{'skill': skill, 'score': score} for skill, score in ranking[:2]],
            "scores": dict(ranking),
            "scores_kind": "uncalibrated_model_reference",
            "model_predicted_skill": best[0],
        }

    def evidence(self, question_id, skill):
        if self.workflow_config:
            return workflow.retrieve(self, question_id, skill, self.workflow_config['retrieval'])
        if skill == "main_idea":
            return {"status": "global", "paragraphs": []}
        question = self.questions[question_id]
        paragraphs = self.passages[question["passage_id"]]["paragraphs"]
        # A printed paragraph reference is a positional cue, independent of the answer.
        reference = re.search(r"\bparagraph\s+(\d+)\b", question["stem"], re.I)
        if reference and 1 <= int(reference[1]) <= len(paragraphs):
            paragraph = paragraphs[int(reference[1]) - 1]
            return {"status": "candidates", "method": "stem_reference", "paragraphs": [paragraph]}

        query = self.retriever.transform([model_text(question)])
        matrix = self.retriever.transform([p["text"] for p in paragraphs])
        scores = cosine_similarity(query, matrix)[0]
        ranked = sorted(zip(paragraphs, scores), key=lambda x: -x[1])
        candidates = [p for p, score in ranked[:2] if score > 0]
        return {
            "status": "candidates" if candidates else "unavailable",
            "method": "tfidf",
            "paragraphs": candidates,
        }

    def recommend(self, question_id, skill, seen, excluded=None):
        excluded = set(excluded or ())
        if self.workflow_config:
            return workflow.recommendations(
                self, question_id, skill, seen, self.workflow_config['recommendation'], excluded=excluded)[0]
        question = self.questions[question_id]
        origin = self.passages[question["passage_id"]]["duplicate_group_id"]
        row = self.indices[question_id]
        options = []
        for candidate in self.questions.values():
            key = candidate["question_id"]
            passage = self.passages[candidate["passage_id"]]
            if (key in seen or key in excluded or passage["duplicate_group_id"] == origin
                    or candidate["status"] != "reviewed" or not candidate["reference_answer"]):
                continue
            idx = self.indices[key]
            if self.decisions[idx]['predicted_skill'] != skill:
                continue
            similarity = float(self.question_vectors[row].multiply(self.question_vectors[idx]).sum())
            score = 0.7 * float(self.scores[idx][self.classes.index(skill)]) + 0.3 * similarity
            options.append((score, key, passage))
        results = []
        used_groups = set()
        for _, key, passage in sorted(options, key=lambda row: (-row[0], row[1])):
            group = passage["duplicate_group_id"]
            if group in used_groups:
                continue
            results.append({
                "question_id": key, "title": passage["title"], "skill": skill,
                "stem": self.questions[key]["stem"],
            })
            used_groups.add(group)
            if len(results) == 3:
                break
        return results

    def article(self, question_id):
        passage = self.passages[self.questions[question_id]["passage_id"]]
        return {"paragraphs": passage["paragraphs"], "count": len(passage["paragraphs"])}

    def analyze(self, question_id, confirmed_skill, reason, seen, *, excluded=None,
                evidence=None, skill_mode=None, skill_note=None):
        if question_id not in self.questions:
            raise DataError('题目不存在或材料不完整。')
        if confirmed_skill not in (None, *SKILLS) or reason not in (None, *REASONS, *LEGACY_REASONS):
            raise DataError("请选择有效的技能或错因。")
        if skill_mode not in (None, 'adopt', 'choose', 'defer', 'legacy'):
            raise DataError("技能确认方式无效。")
        if evidence is not None and not isinstance(evidence, dict):
            raise DataError("依据补充内容格式不正确。")
        excluded = set(excluded or ())
        prediction = self.classification(question_id)
        question = self.questions[question_id]
        suggested = prediction.get('suggested_skill', prediction["predicted_skill"])
        skill = confirmed_skill or suggested
        needs_confirmation = prediction["needs_confirmation"] and confirmed_skill is None
        candidate_only = (prediction.get('prediction_source') in ('rule_abstention', 'model_fallback')
                          or prediction.get('judgment_status') == 'provisional_needs_confirmation')
        source = prediction.get('prediction_source')
        if candidate_only:
            explanation = '题干未命中明确规则；下面是模型候选，请选择或自行判断。'
        elif source == 'explicit_rule':
            explanation = f"题干线索「{prediction.get('rule_cue')}」命中规则。"
        elif source == 'keyword_rules':
            explanation = '关键词规则给出的建议。'
        elif source == 'logistic':
            explanation = '模型参考得分最高的技能。'
        else:
            explanation = '当前分类方案给出的建议。'
        system_suggestion = {
            'skill': suggested, 'label': SKILL_NAMES[suggested],
            'available': not candidate_only, 'candidate_only': candidate_only,
            'source': source, 'explanation': explanation,
            'rule_cue': prediction.get('rule_cue'),
            'reasons': prediction.get('confirmation_reasons', []),
            'candidates': prediction.get('confirmation_candidates', []),
        }
        recommendations = [] if needs_confirmation else self.recommend(
            question_id, skill, seen, excluded=excluded)
        recommendation_meta = {'note': '请先确认技能。' if needs_confirmation else '',
                               'user_excluded': len(excluded)}
        if self.workflow_config and not needs_confirmation:
            recommendations, recommendation_meta = workflow.recommendations(
                self, question_id, skill, seen, self.workflow_config['recommendation'], excluded=excluded)
            recommendation_meta = {**recommendation_meta, 'user_excluded': len(excluded)}
        return {
            **prediction, "confirmed_skill": confirmed_skill, "reason": reason,
            "explanation": question.get("reference_explanation"),
            "evidence": self.evidence(question_id, skill),
            "recommendations": recommendations, 'recommendation_meta': recommendation_meta,
            'effective_skill': skill, 'requires_confirmation': needs_confirmation,
            'reason_source': 'student_self_report' if reason else None,
            'system_suggestion': system_suggestion,
            'user_skill_mode': skill_mode, 'user_skill_note': skill_note,
            'user_evidence': evidence, 'excluded_question_ids': sorted(excluded),
            'operation_hint': operation_hint(question['stem'], skill),
            'learning_guidance': {
                '找错依据': '先回看原文，核对题干线索和实际依据段落，再选择跨文章练习。',
                '句子没理解': '先回看候选段落中的句子与上下文，理解后再开始练习。',
                '选项理解偏差': '先比较选项与原文的支持关系，再做跨文章练习。',
                '不确定': '先确认题目考查技能；无法判断时可保持未确认。',
            }.get(reason, '先核对技能和原文线索，再选择专项练习。'),
        }


