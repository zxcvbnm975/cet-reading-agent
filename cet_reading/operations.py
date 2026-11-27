"""Conservative question-stem hints; never read answers or evaluation labels."""
import re

VERSION = 'stem-operation-hints-v1'
NAMES = {
    'fact_result': '定位事实或结果',
    'reason_purpose': '理解原因、目的或建议',
    'inference': '推导隐含结论',
    'main_idea': '概括主旨',
    'vocabulary': '理解词义或指代',
    'unknown': '训练动作暂不确定',
}


def evidence_scope(stem, skill):
    if skill != 'main_idea':
        return 'local'
    if re.search(r'\bpara(?:graph)?s?\b|\bpara\.|第.{1,3}段|最后一段|末段|首段', stem, re.I):
        return 'paragraph'
    return 'global'


def operation_hint(stem, skill):
    if skill in ('inference', 'main_idea', 'vocabulary'):
        operation = skill
    elif re.search(r'\b(?:why|reason|purpose|recommend|recommendation|advice|suggestion)\b', stem, re.I):
        operation = 'reason_purpose'
    elif re.search(r'\b(?:according to|findings?|results?|what happened|how many|when|where|which of the following)\b', stem, re.I):
        operation = 'fact_result'
    else:
        operation = 'unknown'
    return {'operation': operation, 'label': NAMES[operation],
            'scope': evidence_scope(stem, skill), 'version': VERSION,
            'source': 'stem_and_suggested_or_confirmed_skill', 'human_verified': False}


def compatible(left, right):
    return (left['operation'] != 'unknown' and left['operation'] == right['operation']
            and (left['operation'] != 'main_idea' or left['scope'] == right['scope']))
