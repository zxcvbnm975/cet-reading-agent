"""Explicit, versioned decision policies; rule matches are not probabilities."""
import re

from .baseline import predict_skill
from .data import DataError

EXPLICIT_RULE_VERSION = 'explicit-reading-cues-v1'
EXPLICIT_RULES = (
    ('vocabulary', r'\b(?:closest in meaning|(?:word|phrase) .{0,100} means?|refers? to)\b'),
    ('main_idea', r'\b(?:best title|main idea|mainly about|primarily about|best summariz(?:e|es)|purpose in writing)\b'),
)


def explicit_cue(stem):
    for skill, pattern in EXPLICIT_RULES:
        match = re.search(pattern, stem, re.I)
        if match:
            return {'skill': skill, 'cue': match.group(), 'version': EXPLICIT_RULE_VERSION}
    return None


def policy(config=None):
    result = {'strategy': 'logistic', 'feature_mode': 'stem_options', 'c': 1.0,
              'explicit_rule_version': EXPLICIT_RULE_VERSION}
    if config:
        if set(config) - result.keys():
            raise DataError('Unknown classifier configuration key')
        result.update(config)
    if result['strategy'] not in ('logistic', 'hybrid', 'rules', 'rules_fallback'):
        raise DataError('Unknown classifier strategy')
    if result['feature_mode'] not in ('stem', 'stem_options'):
        raise DataError('Unknown classifier feature mode')
    if result['explicit_rule_version'] != EXPLICIT_RULE_VERSION:
        raise DataError('Classifier explicit rules version differs')
    return result


def decision(stem, model_prediction, strategy):
    if strategy == 'rules':
        return {'predicted_skill': predict_skill(stem), 'prediction_source': 'keyword_rules', 'rule_cue': None}
    if strategy in ('hybrid', 'rules_fallback'):
        cue = explicit_cue(stem)
        if cue:
            return {'predicted_skill': cue['skill'], 'prediction_source': 'explicit_rule', 'rule_cue': cue['cue']}
        if strategy == 'rules_fallback':
            return {'predicted_skill': str(model_prediction), 'prediction_source': 'model_fallback',
                    'rule_cue': None, 'rule_status': 'unmatched',
                    'judgment_status': 'provisional_needs_confirmation'}
    return {'predicted_skill': str(model_prediction), 'prediction_source': 'logistic', 'rule_cue': None}
